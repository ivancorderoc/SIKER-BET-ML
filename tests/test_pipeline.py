"""The shipped model: PregameFeatures inside a scikit-learn Pipeline (specs/data.md, specs/model.md)."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from sikerbet import MODELS_DIR
from sikerbet.pipeline import DEPLOYED_FEATURES, ELO_HFA, PregameFeatures


def test_derived_features_match_their_definitions():
    """DATA-4"""
    raw = pd.DataFrame([{"spread_home": 3.0, "total_line": 45.0, "elo_home": 1600.0, "elo_away": 1500.0, "neutral": 0}])
    x = PregameFeatures().transform(raw).iloc[0]
    assert list(x.index) == DEPLOYED_FEATURES
    assert x.home_implied == 24.0 and x.away_implied == 21.0
    assert x.elo_diff == 100 + ELO_HFA
    assert math.isclose(x.elo_prob, 1 / (1 + 10 ** (-(100 + ELO_HFA) / 400)))


def test_neutral_field_drops_the_home_edge():
    """DATA-4"""
    raw = pd.DataFrame([{"spread_home": 0.0, "total_line": 45.0, "elo_home": 1500.0, "elo_away": 1500.0, "neutral": 1}])
    assert PregameFeatures().transform(raw).elo_diff.iat[0] == 0


def test_release_is_a_pipeline_that_takes_raw_inputs(release):
    """DATA-4: the app never computes derived features itself."""
    pipe = release.bundle["model"]
    assert list(pipe.named_steps) == ["pregame", "model"]
    assert release.bundle["inputs"] == ["spread_home", "total_line", "elo_home", "elo_away", "neutral"]


def test_release_probabilities_are_monotonic_in_the_spread(release):
    """MODEL-7"""
    raw = pd.DataFrame({"spread_home": np.arange(-20, 21, 0.5), "total_line": 45.0,
                        "elo_home": 1500.0, "elo_away": 1500.0, "neutral": 0})
    p = release.bundle["model"].predict_proba(raw)[:, 1]
    assert ((p > 0) & (p < 1)).all()
    assert (np.diff(p) >= -1e-9).all()


@pytest.fixture(scope="module")
def report():
    return json.loads((MODELS_DIR / "report.json").read_text())


def test_report_uses_a_season_split(report):
    """MODEL-1"""
    assert report["split"]["train"] == [2002, 2019] and report["split"]["test_from"] == 2020


def test_feature_set_is_chosen_by_cv(report):
    """MODEL-3"""
    sets = {k: v for k, v in report["feature_sets"].items() if "no market" not in k and k != "all features"}
    assert report["chosen_feature_set"] == min(sets, key=lambda k: sets[k]["cv_logloss"])


def test_search_method_is_recorded(report):
    """MODEL-2, MODEL-4"""
    assert report["search"]["method"] in ("optuna", "coarse-fine")


def test_report_has_the_baselines_and_the_v1_leak(report):
    """MODEL-5"""
    assert {"always home", "betting favorite", "logistic on the spread"} <= set(report["baselines"])
    assert {"with total_points (leak)", "without total_points"} <= set(report["old_recipe"])


def test_deployed_model_passed_the_release_gates(report):
    """MODEL-6, MODEL-7"""
    g = report["gates"]
    assert g["passed"] and g["test_accuracy"] >= 0.64 and g["test_accuracy"] >= g["favorite_accuracy"] - 0.01


def test_deployed_model_was_refit_to_date(release, report):
    """MODEL-8"""
    assert release.bundle["trained_until"] == report["split"]["data_until"]


def test_site_quotes_the_reported_accuracy(client, report):
    """PROD-3: the accuracy on About matches the report of the deployed model."""
    acc = round(100 * report["test"][report.get("final_kind", "logreg")]["accuracy"], 1)
    assert f"{acc} %" in client.get("/about").data.decode()
