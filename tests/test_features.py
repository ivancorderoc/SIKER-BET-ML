"""History features and the pre-kickoff rule (specs/data.md)."""
import numpy as np
import pytest

pytest.importorskip("polars")  # needs requirements-train.txt

from sikerbet import GAMES_CSV
from sikerbet import features as F

HISTORY = ["elo_home", "elo_away", "home_pd5", "away_pd5", "home_pf5", "away_pf5",
           "home_pa5", "away_pa5", "home_win10", "away_win10", "home_ats8", "away_ats8"]


@pytest.fixture(scope="module")
def games():
    g = F.load_games(GAMES_CSV)
    return g[g.season.between(2018, 2019)].reset_index(drop=True)  # small and fast; Elo starts cold, which is fine here


def test_changing_a_games_score_never_changes_its_own_features(games):
    """DATA-1, DATA-2: rewrite one game's final score; its features stay the same, later games move."""
    before = F.build(games)
    i = len(games) // 2
    target = games.game_id.iat[i]
    tweaked = games.copy()
    tweaked.loc[i, ["home_score", "away_score"]] = [70, 0]
    after = F.build(tweaked)
    a = before.set_index("game_id").loc[target, HISTORY + ["spread_home", "total_line"]].astype(float)
    b = after.set_index("game_id").loc[target, HISTORY + ["spread_home", "total_line"]].astype(float)
    assert np.allclose(a.fillna(-999), b.fillna(-999)), "a game's own score leaked into its features"
    later = before.gameday > games.gameday.iat[i]
    home, away = games.home_team.iat[i], games.away_team.iat[i]
    touched = later & (before.home_team.isin([home, away]) | before.away_team.isin([home, away]))
    assert not np.allclose(before.loc[touched, "elo_home"].fillna(0) + before.loc[touched, "elo_away"].fillna(0),
                           after.loc[touched, "elo_home"].fillna(0) + after.loc[touched, "elo_away"].fillna(0)), \
        "the new score should move the Elo of the two teams' later games"


def test_first_game_of_a_team_has_no_form(games):
    """DATA-2: no earlier games, no rolling form."""
    built = F.build(games)
    first = built.sort_values("gameday").drop_duplicates("home_team").iloc[0]
    if first.game_id == built.sort_values("gameday").game_id.iat[0]:
        assert np.isnan(first.home_pd5)


def test_relocated_teams_use_app_codes():
    """DATA-3"""
    g = F.load_games(GAMES_CSV)
    codes = set(g.home_team) | set(g.away_team)
    assert {"LVR", "LAR", "LAC"} <= codes
    assert not codes & {"OAK", "LV", "SD", "STL", "LA"}


def test_humidity_is_not_a_feature():
    """DATA-5"""
    assert not any("humid" in f for f in F.FEATURES)
