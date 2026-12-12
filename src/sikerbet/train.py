"""Train, evaluate and release the Siker-bet model (specs/model.md).

    python -m sikerbet.train                 # train on data/nflverse_games.csv, write models/candidate/
    python -m sikerbet.train --refresh       # download the latest games with nflreadpy first
    python -m sikerbet.train --promote       # copy the candidate into models/ if it passes the gates
    python -m sikerbet.train --quick         # fewer search trials
    python -m sikerbet.train --search coarse-fine   # wide random search, then a narrow one (default: optuna)

Split
    seasons 1999-2001  Elo warm-up only, never trained on
    seasons 2002-2019  training; tuning uses expanding folds that validate on 2016, 2017, 2018, 2019
    seasons 2020-      test, used once at the end
"""
import argparse
import json
import os
import shutil
import time
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler
from sklearn.preprocessing import LabelEncoder

from . import GAMES_CSV, MODELS_DIR
from . import features as F
from .pipeline import build

warnings.filterwarnings("ignore")
OUT = MODELS_DIR / "candidate"
RELEASE_FILES = ("model.joblib", "team_state.json", "report.json", "report.txt")
MIN_ACCURACY = 0.64           # MODEL-6
MAX_GAP_TO_FAVORITE = 0.01    # MODEL-6
MAX_SLOPE_GAP = 0.15          # MODEL-9
MAX_LOG_LOSS_REGRESSION = 0.002  # MODEL-10
RNG = 42
TRAIN_FROM, TEST_FROM = 2002, 2020
CV_SEASONS = [2016, 2017, 2018, 2019]

# The app cannot know rest days or the playoff round, so the deployed model leaves them out
APP_FEATURES = [f for f in F.FEATURES if f not in ("home_rest", "away_rest", "rest_diff", "playoff")]


def metrics(y, p):
    return {"accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p),
            "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p)}


def fmt(m):
    return f"acc {m['accuracy']:.3f} · logloss {m['log_loss']:.4f} · brier {m['brier']:.4f} · auc {m['auc']:.3f}"


def calibration(y, p, bins=10):
    """MODEL-9: reliability on equal-count bins, and the slope/intercept of a logistic fit of y on logit(p)."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    order = np.argsort(p)
    table = []
    for chunk in np.array_split(order, bins):
        table.append({"p_mean": float(p[chunk].mean()), "y_rate": float(y[chunk].mean()), "n": int(len(chunk))})
    ece = sum(abs(t["p_mean"] - t["y_rate"]) * t["n"] for t in table) / len(y)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    fit = LogisticRegression(C=1e6).fit(logit, y)
    return {"slope": float(fit.coef_[0][0]), "intercept": float(fit.intercept_[0]), "ece": float(ece), "bins": table}


def release_gates(report, probe_p, current=None):
    """MODEL-6, MODEL-7, MODEL-9, MODEL-10. `current` is the deployed release's report, if any."""
    kind = report["final_kind"]
    test = report["test"][kind]
    fav = report["baselines"]["betting favorite"]["accuracy"]
    gates = {
        "accuracy_at_least_min": test["accuracy"] >= MIN_ACCURACY,
        "within_gap_of_favorite": test["accuracy"] >= fav - MAX_GAP_TO_FAVORITE,
        "probabilities_inside_0_1": bool(((probe_p > 0) & (probe_p < 1)).all()),
        "monotonic_in_spread": bool((np.diff(probe_p) >= -1e-9).all()),
        "calibrated": abs(report["calibration"]["slope"] - 1) < MAX_SLOPE_GAP,
    }
    if current is not None:
        gates["data_not_older_than_release"] = report["split"]["data_until"] >= current["split"]["data_until"]
        cur = current["test"][current.get("final_kind", "logreg")]["log_loss"]
        gates["log_loss_not_worse"] = test["log_loss"] <= cur + MAX_LOG_LOSS_REGRESSION
    return {k: bool(v) for k, v in gates.items()}


def promote(src, dst, files=None):
    """MODEL-11: copy every release file to a staging folder, then swap each in with an atomic rename."""
    files = files or RELEASE_FILES
    staging = dst / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    for f in files:
        shutil.copy2(src / f, staging / f)  # fails here, before dst is touched, if a file is missing
    for f in files:
        os.replace(staging / f, dst / f)
    staging.rmdir()


# ---------------------------------------------------------------- models

def make_model(kind, params, feats):
    """PregameFeatures + estimator (sikerbet.pipeline.build). Fit it on whole game frames."""
    return build(kind, params, feats)


COARSE = {
    "logreg": {"C": loguniform(1e-4, 1e2)},
    "lgbm": {"learning_rate": loguniform(0.003, 0.2), "n_estimators": randint(100, 1500),
             "num_leaves": randint(3, 64), "min_child_samples": randint(10, 400),
             "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.3, 0.7),
             "reg_lambda": loguniform(1e-3, 30)},
    "catboost": {"learning_rate": loguniform(0.005, 0.2), "iterations": randint(150, 900),
                 "depth": randint(2, 9), "l2_leaf_reg": loguniform(0.5, 50)},
}
INT_PARAMS = {"n_estimators", "num_leaves", "min_child_samples", "iterations", "depth"}
LOG_PARAMS = {"C", "learning_rate", "reg_lambda", "l2_leaf_reg"}


def fine_space(top_params):
    """Narrow each parameter to the range spanned by the best coarse trials, padded a little."""
    space = {}
    for k in top_params[0]:
        vals = np.array([p[k] for p in top_params], dtype=float)
        lo, hi = vals.min(), vals.max()
        if k in INT_PARAMS:
            pad = max(1, int(0.15 * (hi - lo)) + 1)
            space[k] = randint(max(1 if k != "depth" else 2, int(lo) - pad), int(hi) + pad + 1)
        elif k in LOG_PARAMS:
            space[k] = loguniform(lo / 1.5, hi * 1.5)
        else:
            lo, hi = max(0.05, lo - 0.05), min(1.0, hi + 0.05)
            space[k] = uniform(lo, max(hi - lo, 1e-3))
    return space


def cv_score(kind, params, d, feats, trial=None):
    """Expanding-window CV: train on every season before the validation season.
    With an Optuna trial, reports after each fold so bad trials stop early."""
    losses, accs = [], []
    for i, s in enumerate(CV_SEASONS):
        tr, va = d[d.season < s], d[d.season == s]
        m = make_model(kind, params, feats).fit(tr, tr.home_win)
        p = m.predict_proba(va)[:, 1]
        losses.append(log_loss(va.home_win, p))
        accs.append(accuracy_score(va.home_win, p > 0.5))
        if trial is not None:
            trial.report(float(np.mean(losses)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(losses)), float(np.mean(accs))


OPTUNA_SPACE = {
    "logreg": lambda t: {"C": t.suggest_float("C", 1e-4, 1e2, log=True)},
    "lgbm": lambda t: {"learning_rate": t.suggest_float("learning_rate", 0.003, 0.2, log=True),
                       "n_estimators": t.suggest_int("n_estimators", 100, 1500),
                       "num_leaves": t.suggest_int("num_leaves", 3, 64),
                       "min_child_samples": t.suggest_int("min_child_samples", 10, 400),
                       "subsample": t.suggest_float("subsample", 0.5, 1.0),
                       "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
                       "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True)},
    "catboost": lambda t: {"learning_rate": t.suggest_float("learning_rate", 0.005, 0.2, log=True),
                           "iterations": t.suggest_int("iterations", 150, 900),
                           "depth": t.suggest_int("depth", 2, 8),
                           "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 0.5, 50, log=True)},
}


def search_optuna(kind, d, feats, n_trials, log):
    """TPE sampler, same space and folds as the coarse-to-fine search; a median pruner
    stops a trial once its running CV loss is worse than the median after the first fold."""
    accs = {}

    def objective(trial):
        ll, acc = cv_score(kind, OPTUNA_SPACE[kind](trial), d, feats, trial)
        accs[trial.number] = acc
        return ll

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RNG),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = len(study.trials) - len(done)
    log(f"  {kind:8s} optuna {n_trials:3d} trials in {time.time() - t0:5.0f}s · {pruned} pruned · best logloss {study.best_value:.4f} acc {accs[study.best_trial.number]:.3f}")
    trials = [{"stage": "optuna" if t in done else "pruned", "params": t.params,
               "logloss": t.value if t in done else np.nan, "acc": accs.get(t.number, np.nan)} for t in study.trials]
    best = {"stage": "optuna", "params": study.best_params, "logloss": study.best_value, "acc": accs[study.best_trial.number]}
    return best, trials


def search(kind, d, feats, n_coarse, n_fine, log):
    trials = []
    for stage, space, n in (("coarse", COARSE[kind], n_coarse), ("fine", None, n_fine)):
        if stage == "fine":
            best = sorted(trials, key=lambda t: t["logloss"])[:5]
            space = fine_space([t["params"] for t in best])
        t0 = time.time()
        for params in ParameterSampler(space, n_iter=n, random_state=RNG + (stage == "fine")):
            params = {k: (int(v) if k in INT_PARAMS else float(v)) for k, v in params.items()}
            ll, acc = cv_score(kind, params, d, feats)
            trials.append({"stage": stage, "params": params, "logloss": ll, "acc": acc})
        best = min(trials, key=lambda t: t["logloss"])
        stage_best = min((t for t in trials if t["stage"] == stage), key=lambda t: t["logloss"])
        log(f"  {kind:8s} {stage:6s} {n:3d} trials in {time.time() - t0:5.0f}s · stage best logloss {stage_best['logloss']:.4f} acc {stage_best['acc']:.3f} · overall best {best['logloss']:.4f}")
    return min(trials, key=lambda t: t["logloss"]), trials


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="download the latest games with nflreadpy")
    ap.add_argument("--search", choices=["optuna", "coarse-fine"], default="optuna")
    ap.add_argument("--promote", action="store_true", help="copy the candidate into models/ if it passes the gates")
    args = ap.parse_args()
    n_coarse = {"logreg": 20, "lgbm": 40, "catboost": 20}
    n_fine = {"logreg": 15, "lgbm": 25, "catboost": 12}
    if args.quick:
        n_coarse = {k: max(4, v // 5) for k, v in n_coarse.items()}
        n_fine = {k: max(3, v // 5) for k, v in n_fine.items()}

    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    snapshot = GAMES_CSV
    source = F.fetch_games(snapshot) if args.refresh or not snapshot.exists() else snapshot
    g = F.build(F.load_games(source))
    d = g[g.played & (g.home_score != g.away_score) & (g.season >= TRAIN_FROM)].copy()
    train, test = d[d.season < TEST_FROM], d[d.season >= TEST_FROM]
    log(f"games: train {len(train)} ({TRAIN_FROM}-{TEST_FROM - 1}) · test {len(test)} ({TEST_FROM}-{int(d.season.max())}, up to {d.gameday.max():%Y-%m-%d})")
    report = {"split": {"train": [TRAIN_FROM, TEST_FROM - 1], "test_from": TEST_FROM, "n_train": len(train), "n_test": len(test),
                        "data_until": f"{d.gameday.max():%Y-%m-%d}"}}

    # 1. Baselines
    log("\n## Baselines on the test seasons")
    base = {
        "always home": np.full(len(test), train.home_win.mean()),
        "betting favorite": np.where(test.spread_home > 0, 0.66, np.where(test.spread_home < 0, 0.34, 0.5)),
    }
    lr_spread = LogisticRegression().fit(train[["spread_home"]], train.home_win)
    base["logistic on the spread"] = lr_spread.predict_proba(test[["spread_home"]])[:, 1]
    report["baselines"] = {}
    for name, p in base.items():
        m = metrics(test.home_win, p)
        report["baselines"][name] = m
        log(f"  {name:24s} {fmt(m)}")

    # 2. The deployed model's recipe, with and without total_points
    log("\n## The deployed model's recipe (CatBoost defaults, same split)")
    old = d.copy()
    old["spread_favorite"] = -old.spread_home.abs()
    old["team_favorite"] = np.where(old.spread_home > 0, old.home_team, np.where(old.spread_home < 0, old.away_team, "PICK"))
    old["total_points"] = old.home_score + old.away_score  # the leak: the final score of the game itself
    enc = LabelEncoder().fit(pd.concat([old.home_team, old.away_team, old.team_favorite]))
    for c, src in (("team_home_encoded", "home_team"), ("team_away_encoded", "away_team"), ("team_favorite_id_encoded", "team_favorite")):
        old[c] = enc.transform(old[src])
    old_feats = ["spread_favorite", "total_line", "temp", "team_home_encoded", "team_away_encoded", "team_favorite_id_encoded"]
    report["old_recipe"] = {}
    from catboost import CatBoostClassifier
    for name, feats in (("with total_points (leak)", old_feats + ["total_points"]), ("without total_points", old_feats)):
        o_tr, o_te = old[old.season < TEST_FROM], old[old.season >= TEST_FROM]
        m = CatBoostClassifier(random_seed=RNG, verbose=0, thread_count=2, allow_writing_files=False).fit(o_tr[feats], o_tr.home_win)
        r = metrics(o_te.home_win, m.predict_proba(o_te[feats])[:, 1])
        report["old_recipe"][name] = r
        log(f"  {name:24s} {fmt(r)}")

    # 3. Feature sets, judged by CV with a plain logistic regression
    log("\n## Feature sets (logistic regression, CV log loss on 2016-2019)")
    no_market = [f for f in APP_FEATURES if f not in ("spread_home", "total_line", "home_implied", "away_implied")]
    sets = {"spread only": ["spread_home"],
            "lines": ["spread_home", "total_line", "home_implied", "away_implied"],
            "lines + Elo": ["spread_home", "total_line", "home_implied", "away_implied", "elo_diff", "elo_prob"],
            "lines + Elo + form": ["spread_home", "total_line", "home_implied", "away_implied", "elo_diff", "elo_prob",
                                   "form_diff", "home_win10", "away_win10"],
            "app features": APP_FEATURES, "all features": F.FEATURES,
            "no market (Elo, form, context)": no_market}
    report["feature_sets"] = {}
    for name, fs in sets.items():
        ll, acc = cv_score("logreg", {"C": 0.1}, train, fs)
        lr = make_model("logreg", {"C": 0.1}, fs).fit(train, train.home_win)
        t = metrics(test.home_win, lr.predict_proba(test)[:, 1])
        report["feature_sets"][name] = {"cv_logloss": ll, "cv_acc": acc, "test": t, "features": fs}
        log(f"  {name:31s} CV logloss {ll:.4f} acc {acc:.3f} | test acc {t['accuracy']:.3f} logloss {t['log_loss']:.4f}")
    candidates = {k: v for k, v in report["feature_sets"].items() if "no market" not in k and k != "all features"}
    chosen = min(candidates, key=lambda k: candidates[k]["cv_logloss"])
    report["chosen_feature_set"] = chosen
    log(f"  chosen by CV (app-servable only): {chosen}")

    # 4. Hyperparameter search per model, same budget for both methods
    log(f"\n## {'Optuna' if args.search == 'optuna' else 'Coarse-to-fine'} search ({chosen})")
    feats = sets[chosen]
    best = {}
    report["search"] = {"method": args.search}
    for kind in ("logreg", "lgbm", "catboost"):
        if args.search == "optuna":
            b, trials = search_optuna(kind, train, feats, n_coarse[kind] + n_fine[kind], log)
            report["search"][kind] = {"best": b, "n_trials": len(trials),
                                      "pruned": sum(t["stage"] == "pruned" for t in trials)}
        else:
            b, trials = search(kind, train, feats, n_coarse[kind], n_fine[kind], log)
            report["search"][kind] = {"best": b, "n_trials": len(trials),
                                      "coarse_best": min(t["logloss"] for t in trials if t["stage"] == "coarse"),
                                      "fine_best": min(t["logloss"] for t in trials if t["stage"] == "fine")}
        best[kind] = b
        pd.DataFrame([{**t["params"], "stage": t["stage"], "logloss": t["logloss"], "acc": t["acc"]} for t in trials]) \
            .to_csv(OUT / f"search_{kind}.csv", index=False)

    # 5. Test once
    log("\n## Tuned models on the test seasons")
    report["test"] = {}
    preds = {}
    for kind, b in best.items():
        m = make_model(kind, b["params"], feats).fit(train, train.home_win)
        preds[kind] = m.predict_proba(test)[:, 1]
        report["test"][kind] = metrics(test.home_win, preds[kind])
        log(f"  {kind:24s} {fmt(report['test'][kind])}")
    blend = np.mean(list(preds.values()), axis=0)
    report["test"]["blend"] = metrics(test.home_win, blend)
    log(f"  {'blend of the three':24s} {fmt(report['test']['blend'])}")
    per_season = pd.DataFrame({"season": test.season, "y": test.home_win, "p": blend,
                               "fav": (test.spread_home > 0).astype(float)})
    log("\n  accuracy by season (blend vs betting favorite)")
    report["by_season"] = {}
    for s, x in per_season.groupby("season"):
        a, f = accuracy_score(x.y, x.p > 0.5), accuracy_score(x.y, x.fav)
        report["by_season"][int(s)] = {"model": a, "favorite": f, "games": len(x)}
        log(f"    {s}  model {a:.3f} · favorite {f:.3f} · {len(x)} games")

    # 6. The shipped family is logistic regression (MODEL-3): the app installs scikit-learn only.
    # LightGBM and CatBoost stay in the report as comparisons.
    kind = "logreg"
    params = best[kind]["params"]
    report["final_kind"] = kind
    report["best_cv_kind"] = min(("logreg", "lgbm", "catboost"), key=lambda k: best[k]["logloss"])
    report["calibration"] = calibration(test.home_win.values, preds[kind])
    c = report["calibration"]
    log(f"\n## Calibration (test, {kind}): slope {c['slope']:.2f} · intercept {c['intercept']:+.2f} · ECE {c['ece']:.3f}")

    # 7. Final model: refit on every season 2002 to date
    log(f"\n## Final model: {kind}, refit on {TRAIN_FROM}-{int(d.season.max())}")
    final = make_model(kind, params, feats).fit(d, d.home_win)
    est = final.named_steps["model"]
    if kind == "lgbm":
        imp = pd.Series(est.booster_.feature_importance("gain"), index=feats)
    elif kind == "catboost":
        imp = pd.Series(est.get_feature_importance(), index=feats)
    else:
        lr = est[-1]
        imp = pd.Series(np.abs(lr.coef_[0][:len(feats)]), index=feats)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    report["importance"] = imp.round(4).to_dict()
    log("  importance: " + ", ".join(f"{k} {v:.2f}" for k, v in imp.head(8).items()))
    # Release gates (MODEL-6, 7, 9, 10)
    acc, fav = report["test"][kind]["accuracy"], report["baselines"]["betting favorite"]["accuracy"]
    probe = pd.DataFrame({"spread_home": np.arange(-14, 15, 1.0), "total_line": 45.0,
                          "elo_home": 1500.0, "elo_away": 1500.0, "neutral": 0})
    current_report = MODELS_DIR / "report.json"
    current = json.loads(current_report.read_text()) if current_report.exists() else None
    gates = release_gates(report, final.predict_proba(probe)[:, 1], current)
    report["gates"] = {**gates, "passed": all(gates.values()), "test_accuracy": acc, "favorite_accuracy": fav}
    log(f"\n## Release gates: {'pass' if all(gates.values()) else 'FAIL'} " + ", ".join(f"{k} {v}" for k, v in gates.items()))

    bundle = {"model": final, "features": feats, "inputs": list(probe.columns), "kind": kind, "params": params,
              "version": f"{d.gameday.max():%Y-%m-%d}.{time.strftime('%H%M')}", "trained_until": f"{d.gameday.max():%Y-%m-%d}",
              "test_metrics": report["test"][kind]}
    joblib.dump(bundle, OUT / "model.joblib")
    (OUT / "team_state.json").write_text(json.dumps(F.team_state(g), indent=1))
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))
    (OUT / "report.txt").write_text("\n".join(lines))
    log(f"\nwrote {OUT}")

    if args.promote:
        if not all(gates.values()):
            log("not promoted: the release gates failed")
            raise SystemExit(1)
        promote(OUT, MODELS_DIR)
        log(f"promoted to {MODELS_DIR}")


if __name__ == "__main__":
    main()
