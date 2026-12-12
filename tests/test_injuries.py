"""Injury signals shown on the pick (specs/data.md, DATA-6 and DATA-7)."""
import pandas as pd

from sikerbet import injuries as I


def test_starter_is_60_percent_of_snaps_over_prior_games():
    """DATA-6: the share comes from games before the report week, never the week itself."""
    snaps = pd.DataFrame({
        "k": [202601, 202602, 202603, 202604, 202601, 202602, 202603],
        "team": ["KC"] * 7,
        "full_name": ["A"] * 4 + ["B"] * 3,
        "avg_share": [0.9, 0.9, 0.9, 0.1, 0.3, 0.3, 0.3],
    })
    reports = pd.DataFrame({"season": [2026, 2026], "week": [4, 4], "team": ["KC", "KC"],
                            "full_name": ["A", "B"], "report_status": ["Out", "Out"]})
    out = I.with_starter_flag(reports, snaps).set_index("full_name")
    assert out.loc["A", "starter"]          # week 3 average 0.9, the 0.1 of week 4 is not used
    assert not out.loc["B", "starter"]


def test_usual_qb_is_the_most_frequent_recent_starter():
    """DATA-7"""
    days = pd.date_range("2026-09-07", periods=8, freq="7D")
    qbs = ["q1", "q1", "q1", "q1", "q1", "q2", "q1", "q1"]
    games = pd.DataFrame({
        "game_id": [f"g{i}" for i in range(8)], "gameday": days,
        "home_team": ["KC"] * 8, "away_team": [f"X{i}" for i in range(8)],
        "home_qb_id": qbs, "home_qb_name": [q.upper() for q in qbs],
        "away_qb_id": [f"o{i}" for i in range(8)], "away_qb_name": [f"O{i}" for i in range(8)],
    })
    kc = I.usual_qb(games).query("team == 'KC'").set_index("game_id")
    assert kc.loc["g5", "qb_backup"] == 1 and kc.loc["g5", "usual_qb_name"] == "Q1"
    assert kc.loc["g6", "qb_backup"] == 0
