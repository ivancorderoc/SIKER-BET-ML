"""Input rules, neutral sites, this week's games, Elo and injury constants, data validation,
release gates and promotion."""
import json
from datetime import date

import numpy as np
import pytest

# ------------------------------------------------------------ APP-4 edges

@pytest.mark.parametrize("total, ok", [("25", True), ("70", True), ("24.5", False), ("70.5", False)])
def test_total_range_edges(client, game, total, ok):
    """APP-4"""
    response = client.post("/result", data={**game, "over_under_line": total})
    assert response.status_code == (200 if ok else 400)


def test_pickem_needs_a_zero_spread_and_zero_needs_pickem(client, game):
    """APP-4"""
    assert client.post("/result", data={**game, "team_favorite_id_encoded": "PICK"}).status_code == 400
    assert client.post("/result", data={**game, "Spread_favorite": "0"}).status_code == 400
    ok = client.post("/result", data={**game, "team_favorite_id_encoded": "PICK", "Spread_favorite": "0"})
    assert ok.status_code == 200


def test_the_form_and_hints_show_the_real_range(client):
    """APP-4"""
    html = client.get("/promo").data.decode()
    assert "25 to 70" in html and "No minus needed" in html
    # plain text inputs on the decimal pad, no pattern: Safari can drop a decimal comma from a number input
    # and compiles pattern with the stricter v-flag regex rules
    assert 'id="Spread_favorite" required inputmode="decimal"' in html
    assert 'type="number"' not in html and "pattern=" not in html


@pytest.mark.parametrize("typed", ["3.5", "-3.5", "−3.5", "3,5", " 3.5 "])
def test_the_spread_reads_the_same_with_or_without_a_minus(client, game, typed):
    """APP-4: the iOS decimal pad has no minus key and, in Spanish, a comma for the decimal"""
    import re
    pick = lambda html: re.search(r'id="pickCall">([^<]+)', html).group(1)  # noqa: E731
    reference = client.post("/result", data={**game, "Spread_favorite": "-3.5"}).data.decode()
    response = client.post("/result", data={**game, "Spread_favorite": typed})
    assert response.status_code == 200
    assert pick(response.data.decode()) == pick(reference)


@pytest.mark.parametrize("typed", ["1e1", "1_0", "nan", "inf", "٣.٥", "3,5,5", "--3.5"])
def test_only_plain_numbers_are_numbers(client, game, typed):
    """APP-4"""
    response = client.post("/result", data={**game, "Spread_favorite": typed})
    assert response.status_code == 400 and b"as numbers" in response.data


def test_the_total_accepts_a_decimal_comma(client, game):
    """APP-4"""
    assert client.post("/result", data={**game, "over_under_line": "44,5"}).status_code == 200


def test_hero_scroll_fix_keeps_the_look():
    """APP-11"""
    css = _repo_file("app", "static", "css", "style.css")
    assert "100svh" in css and "100dvh" not in css
    assert ".poster__photo { transform: translateZ(0); contain: paint; }" in css
    # the look stays: the CSS treatment on the photo and the SVG grain
    assert 'filter: saturate(1.15) contrast(1.08); mix-blend-mode: lighten;' in css
    assert "feTurbulence" in css


# ------------------------------------------------------------ DATA-9 neutral sites

def test_a_neutral_site_removes_the_home_edge(release):
    """DATA-9"""
    home, _ = release.predict_home_win("BUF", "KC", "PICK", 0, 45)
    neutral, details = release.predict_home_win("BUF", "KC", "PICK", 0, 45, neutral=True)
    assert neutral < home
    elo = release.teams
    assert details["elo_diff"] == pytest.approx(elo["BUF"]["elo"] - elo["KC"]["elo"])


def test_the_neutral_flag_reaches_the_pick_from_the_form(client, game):
    """DATA-9"""
    pick = {**game, "team_favorite_id_encoded": "PICK", "Spread_favorite": "0"}
    home = client.post("/result", data=pick).data
    neutral = client.post("/result", data={**pick, "neutral": "1"}).data
    assert home != neutral and b"neutral site" in neutral


def test_upcoming_games_carry_the_neutral_flag(release):
    """DATA-9"""
    assert all("neutral" in g for g in release.upcoming["games"])


# ------------------------------------------------------------ APP-2 freshness

def _release_with(release, generated, games):
    from copy import copy
    r = copy(release)
    r.upcoming = {"generated": generated, "games": games}
    return r


def _game(day, spread=-3.0):
    return {"home": "BUF", "away": "KC", "gameday": day, "gametime_et": "13:00", "favorite": "BUF",
            "spread": spread, "total": 45.0, "neutral": False,
            "injuries": {s: {"qb": None, "starters": []} for s in ("home", "away")}}


def test_this_week_drops_played_games_and_stale_files(release):
    """APP-2"""
    today = date(2026, 12, 12)
    r = _release_with(release, "2026-12-10T12:00:00", [_game("2026-12-11"), _game("2026-12-13")])
    assert [g["gameday"] for g in r.this_week(today)] == ["2026-12-13"]
    stale = _release_with(release, "2026-12-01T12:00:00", [_game("2026-12-13")])
    assert stale.this_week(today) == []
    assert stale.injury_report("BUF", "KC", today) is None


def test_this_week_skips_games_without_a_line(release):
    """APP-2"""
    r = _release_with(release, "2026-12-10T12:00:00", [_game("2026-12-13", spread=None)])
    assert r.this_week(date(2026, 12, 12)) == []


# ------------------------------------------------------------ DATA-10 constants

def test_elo_constants_are_pinned():
    """DATA-10"""
    from sikerbet import pipeline
    pytest.importorskip("polars")
    from sikerbet import features
    assert pipeline.ELO_HFA == 48.0
    assert features.ELO_K == 20.0
    assert pytest.approx(2 / 3) == features.ELO_CARRY


def test_injury_constants_are_pinned():
    """DATA-6, DATA-7"""
    from sikerbet import injuries
    assert (injuries.STARTER_SHARE, injuries.STARTER_GAMES, injuries.QB_WINDOW) == (0.6, 4, 6)


def test_a_release_with_another_home_edge_is_refused(tmp_path):
    """DATA-10"""
    import shutil

    from sikerbet import MODELS_DIR
    from sikerbet.predict import Release
    for f in ("model.joblib", "report.json"):
        shutil.copy2(MODELS_DIR / f, tmp_path / f)
    state = json.loads((MODELS_DIR / "team_state.json").read_text())
    state["elo_hfa"] = 65
    (tmp_path / "team_state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="home edge"):
        Release(tmp_path)


# ------------------------------------------------------------ DATA-8 validation

@pytest.fixture
def games():
    pl = pytest.importorskip("polars")
    from sikerbet import GAMES_CSV
    return pl.read_csv(GAMES_CSV, infer_schema_length=10000)


def test_the_snapshot_passes_validation(games):
    """DATA-8"""
    from sikerbet.features import validate_games
    validate_games(games, games.height)


@pytest.mark.parametrize("breakage, message", [
    ("shrunk", "fewer than"),
    ("duplicate", "duplicate game_id"),
    ("no_line", "without a spread or total"),
    ("wild_total", "total outside"),
    ("missing_column", "missing columns"),
])
def test_a_broken_download_is_refused(games, breakage, message):
    """DATA-8"""
    import polars as pl

    from sikerbet.features import validate_games
    previous = games.height
    if breakage == "shrunk":
        games = games.head(previous - 1)
    elif breakage == "duplicate":
        games = pl.concat([games, games.head(1)])
        previous = 0
    elif breakage == "no_line":
        games = games.with_columns(pl.when(pl.col("season") == 2010).then(None)
                                   .otherwise(pl.col("spread_line")).alias("spread_line"))
    elif breakage == "wild_total":
        games = games.with_columns(pl.when(pl.col("season") == 2010).then(90.0)
                                   .otherwise(pl.col("total_line")).alias("total_line"))
    elif breakage == "missing_column":
        games = games.drop("total_line")
    with pytest.raises(ValueError, match=message):
        validate_games(games, previous)


# ------------------------------------------------------------ MODEL-6/7/9/10 gates

def _report(acc=0.667, fav=0.667, slope=1.0, log_loss=0.60, until="2026-12-10"):
    return {"final_kind": "logreg", "test": {"logreg": {"accuracy": acc, "log_loss": log_loss}},
            "baselines": {"betting favorite": {"accuracy": fav}},
            "calibration": {"slope": slope}, "split": {"data_until": until}}


GOOD_PROBE = np.linspace(0.2, 0.8, 29)


@pytest.mark.parametrize("change, gate", [
    ({"acc": 0.635, "fav": 0.64}, "accuracy_at_least_min"),
    ({"acc": 0.655}, "within_gap_of_favorite"),
    ({"slope": 1.2}, "calibrated"),
])
def test_each_gate_fails_on_its_own(change, gate):
    """MODEL-6, MODEL-9"""
    pytest.importorskip("optuna")
    from sikerbet.train import release_gates
    assert all(release_gates(_report(), GOOD_PROBE).values())
    gates = release_gates(_report(**change), GOOD_PROBE)
    assert [k for k, v in gates.items() if not v] == [gate]


def test_probability_gates():
    """MODEL-7"""
    pytest.importorskip("optuna")
    from sikerbet.train import release_gates
    assert not release_gates(_report(), GOOD_PROBE[::-1])["monotonic_in_spread"]
    assert not release_gates(_report(), np.r_[0.0, GOOD_PROBE[1:]])["probabilities_inside_0_1"]


def test_no_regression_against_the_deployed_release():
    """MODEL-10"""
    pytest.importorskip("optuna")
    from sikerbet.train import release_gates
    current = _report()
    assert all(release_gates(_report(log_loss=0.6015), GOOD_PROBE, current).values())
    assert not release_gates(_report(log_loss=0.603), GOOD_PROBE, current)["log_loss_not_worse"]
    assert not release_gates(_report(until="2026-12-01"), GOOD_PROBE, current)["data_not_older_than_release"]


def test_the_deployed_release_reports_its_calibration(release):
    """MODEL-9"""
    cal = release.report["calibration"]
    assert abs(cal["slope"] - 1) < 0.15
    assert len(cal["bins"]) == 10 and sum(b["n"] for b in cal["bins"]) > 1000


def test_calibration_of_a_perfect_forecaster():
    """MODEL-9"""
    pytest.importorskip("optuna")
    from sikerbet.train import calibration
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    c = calibration((rng.uniform(size=p.size) < p).astype(int), p)
    assert c["slope"] == pytest.approx(1, abs=0.08) and c["ece"] < 0.02


# ------------------------------------------------------------ MODEL-11 promotion

def test_promote_swaps_every_file_or_none(tmp_path):
    """MODEL-11"""
    pytest.importorskip("optuna")
    from sikerbet.train import promote
    src, dst = tmp_path / "candidate", tmp_path / "models"
    src.mkdir()
    dst.mkdir()
    for f in ("a", "b"):
        (src / f).write_text("new")
        (dst / f).write_text("old")
    with pytest.raises(FileNotFoundError):
        promote(src, dst, ("a", "b", "missing"))
    assert [(dst / f).read_text() for f in ("a", "b")] == ["old", "old"]
    promote(src, dst, ("a", "b"))
    assert [(dst / f).read_text() for f in ("a", "b")] == ["new", "new"]
    assert not (dst / ".staging").exists()


# ------------------------------------------------------------ OPS-4/5

def _repo_file(*parts):
    from pathlib import Path
    return Path(__file__).resolve().parents[1].joinpath(*parts).read_text()


def test_render_waits_for_ci():
    """OPS-4"""
    render = _repo_file("render.yaml")
    assert "autoDeployTrigger: checksPass" in render and "uv sync --locked --no-dev" in render


def test_ci_checks_the_runtime_only_install():
    """OPS-5"""
    wf = _repo_file(".github", "workflows", "tests.yml")
    assert "uv sync --locked --no-dev" in wf and "app-runtime" in wf
