"""The release in models/ as the app loads it (sikerbet.predict)."""
import math

import pytest



def test_probability_is_a_probability(release):
    """MODEL-7"""
    p, _ = release.predict_home_win("BUF", "KC", "BUF", -3, 45)
    assert 0 < p < 1


def test_features_are_consistent(release):
    """DATA-4"""
    _, d = release.predict_home_win("BUF", "KC", "BUF", -3, 45)
    assert d["spread_home"] == 3
    assert math.isclose(d["home_implied"] + d["away_implied"], d["total"])
    assert math.isclose(d["home_implied"] - d["away_implied"], d["spread_home"])
    assert 0 < d["elo_prob"] < 1


def test_pick_em_means_no_spread(release):
    """APP-3"""
    _, d = release.predict_home_win("BUF", "KC", "PICK", 0, 45)
    assert d["spread_home"] == 0


def test_who_is_favored_moves_the_probability(release):
    """MODEL-7"""
    # Same game and line; only the favorite changes
    p_away_fav, _ = release.predict_home_win("BUF", "KC", "KC", -3, 45)
    p_home_fav, _ = release.predict_home_win("BUF", "KC", "BUF", -3, 45)
    assert p_away_fav < p_home_fav


def test_every_team_in_the_form_has_a_rating(release):
    """DATA-3"""
    from sikerbet.teams import NAMES
    for code in NAMES:
        release.predict_home_win(code, "KC" if code != "KC" else "BUF", "PICK", 0, 45)


@pytest.mark.parametrize("home, away, favorite", [("BUF", "BUF", "BUF"), ("BUF", "KC", "MIA"), ("ZZZ", "KC", "KC")])
def test_invalid_games_raise(release, home, away, favorite):
    """APP-4"""
    with pytest.raises(ValueError):
        release.predict_home_win(home, away, favorite, -3, 45)


def test_upcoming_games_are_well_formed(release):
    """APP-2"""
    from sikerbet.teams import NAMES
    for g in release.this_week():
        assert g["home"] in NAMES and g["away"] in NAMES
        assert g["favorite"] in (g["home"], g["away"], "PICK")
        assert -30 <= g["spread"] <= 0 and 30 <= g["total"] <= 64
        assert set(g["injuries"]) == {"home", "away"}


def test_injury_report_only_for_scheduled_matchups(release):
    """APP-7"""
    assert release.injury_report("ZZZ", "YYY") is None


def test_app_works_without_upcoming_file(release, monkeypatch):
    """APP-2: no upcoming.json, no game cards, no error."""
    monkeypatch.setattr(release, "upcoming", {"games": []})
    assert release.this_week() == []
