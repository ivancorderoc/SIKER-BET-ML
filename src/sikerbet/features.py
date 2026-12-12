"""History-based and context features for NFL games (specs/data.md).

Every feature for a game is computed from information available before kickoff
(DATA-1): the betting lines, the schedule, the stadium, the weather forecast and the
results of earlier games (DATA-2). Per-game arithmetic on these (implied points, the
Elo gap) lives in sikerbet.pipeline.PregameFeatures so it runs inside the model.
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from .pipeline import ELO_HFA
from .teams import CODE_MAP as TEAM_MAP

ELO_START = 1500.0
ELO_MEAN = 1505.0
ELO_K = 20.0
ELO_CARRY = 2 / 3       # share of last season's rating kept

FORM_N = 5              # games in the short form window
WIN_N = 10              # games in the win-rate window
ATS_N = 8               # games in the against-the-spread window

FEATURES = [
    "spread_home", "total_line", "home_implied", "away_implied",
    "elo_home", "elo_away", "elo_diff", "elo_prob",
    "home_pd5", "away_pd5", "home_pf5", "away_pf5", "home_pa5", "away_pa5",
    "home_win10", "away_win10", "home_ats8", "away_ats8",
    "form_diff", "home_rest", "away_rest", "rest_diff",
    "div_game", "indoor", "temp", "wind", "neutral", "playoff",
]


REQUIRED_COLUMNS = ["game_id", "season", "game_type", "week", "gameday", "gametime", "home_team", "away_team",
                    "home_score", "away_score", "location", "spread_line", "total_line", "roof", "temp", "wind",
                    "home_rest", "away_rest", "div_game", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name"]


def validate_games(games, previous_rows=0):
    """DATA-8: refuse a download that is malformed, shrunk or missing lines. `games` is a Polars frame."""
    import polars as pl

    problems = []
    missing = [c for c in REQUIRED_COLUMNS if c not in games.columns]
    if missing:
        problems.append(f"missing columns {missing}")
    else:
        if games.height < previous_rows:
            problems.append(f"{games.height} games, fewer than the {previous_rows} in the snapshot")
        if games["game_id"].n_unique() != games.height:
            problems.append("duplicate game_id")
        played = games.filter(pl.col("home_score").is_not_null() & (pl.col("season") >= 2002))
        no_line = played.filter(pl.col("spread_line").is_null() | pl.col("total_line").is_null()).height
        if no_line:
            problems.append(f"{no_line} played games since 2002 without a spread or total")
        if played.filter(pl.col("spread_line").abs() > 30).height:
            problems.append("a spread beyond 30 points")
        if played.filter((pl.col("total_line") < 25) | (pl.col("total_line") > 70)).height:
            problems.append("a total outside 25-70")
        latest = played.filter(pl.col("season") == played["season"].max())
        teams = set(latest["home_team"].replace(TEAM_MAP).to_list()) | set(latest["away_team"].replace(TEAM_MAP).to_list())
        if len(teams) != 32:
            problems.append(f"{len(teams)} teams in the latest season")
    if problems:
        raise ValueError("nflverse download rejected: " + "; ".join(problems))
    return games


def fetch_games(snapshot=None):
    """Download every game (1999 to today) from nflverse with nflreadpy and validate it (DATA-8).
    With `snapshot`, replace that CSV only once the download has passed."""
    import os

    import nflreadpy as nfl
    import polars as pl

    games = nfl.load_schedules()
    previous = pl.read_csv(snapshot, infer_schema_length=10000).height if snapshot and os.path.exists(snapshot) else 0
    validate_games(games, previous)
    if snapshot is not None:
        tmp = f"{snapshot}.tmp"
        games.write_csv(tmp)
        os.replace(tmp, snapshot)
    return games


def load_games(source):
    """`source` is a CSV path or a Polars DataFrame from fetch_games()."""
    import polars as pl

    games = source if isinstance(source, pl.DataFrame) else pl.read_csv(source, infer_schema_length=10000)
    games = (
        games
        .with_columns(
            pl.col("home_team").replace(TEAM_MAP),
            pl.col("away_team").replace(TEAM_MAP),
            pl.col("gameday").cast(pl.Utf8).str.to_date("%Y-%m-%d"),
            (pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()).alias("played"),
        )
        .sort(["gameday", "gametime", "game_id"], nulls_last=False)
    )
    g = games.to_pandas()
    g["gameday"] = pd.to_datetime(g["gameday"])
    return g


def _elo(g):
    """Pre-game Elo for both teams. Updates only on played games."""
    rating = defaultdict(lambda: ELO_START)
    last_season = {}
    pre_h, pre_a = np.empty(len(g)), np.empty(len(g))
    for i, r in enumerate(g.itertuples(index=False)):
        for t in (r.home_team, r.away_team):
            if t in last_season and last_season[t] != r.season:
                rating[t] = rating[t] * ELO_CARRY + ELO_MEAN * (1 - ELO_CARRY)
            last_season[t] = r.season
        eh, ea = rating[r.home_team], rating[r.away_team]
        pre_h[i], pre_a[i] = eh, ea
        if not r.played:
            continue
        hfa = 0.0 if r.location == "Neutral" else ELO_HFA
        diff = eh + hfa - ea
        expected = 1 / (1 + 10 ** (-diff / 400))
        margin = r.home_score - r.away_score
        outcome = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        winner_diff = diff if margin > 0 else -diff
        mult = np.log(abs(margin) + 1) * 2.2 / (winner_diff * 0.001 + 2.2) if margin else 1.0
        shift = ELO_K * mult * (outcome - expected)
        rating[r.home_team] += shift
        rating[r.away_team] -= shift
    return pre_h, pre_a, dict(rating), last_season


def _team_log(g):
    """One row per team per game, with outcomes only for played games."""
    home = pd.DataFrame({
        "game_id": g.game_id, "gameday": g.gameday, "team": g.home_team,
        "pf": g.home_score, "pa": g.away_score, "spread": g.spread_line,
    })
    away = pd.DataFrame({
        "game_id": g.game_id, "gameday": g.gameday, "team": g.away_team,
        "pf": g.away_score, "pa": g.home_score, "spread": -g.spread_line,
    })
    log = pd.concat([home, away]).sort_values(["team", "gameday", "game_id"]).reset_index(drop=True)
    log["pd"] = log.pf - log.pa
    log["win"] = np.where(log.pd.isna(), np.nan, (log.pd > 0).astype(float) + 0.5 * (log.pd == 0))
    # spread_line is points the team was favored by; it covers when it wins by more
    log["ats"] = np.where(log.pd.isna(), np.nan, (log.pd > log.spread).astype(float))
    grp = log.groupby("team", group_keys=False)

    def roll(col, n):
        # shift(1): only games before this one
        return grp[col].apply(lambda s: s.shift(1).rolling(n, min_periods=1).mean())

    log["pd5"], log["pf5"], log["pa5"] = roll("pd", FORM_N), roll("pf", FORM_N), roll("pa", FORM_N)
    log["win10"], log["ats8"] = roll("win", WIN_N), roll("ats", ATS_N)
    return log


def build(g):
    """Return g with the FEATURES columns and the target `home_win`."""
    g = g.copy()
    g["elo_home"], g["elo_away"], _, _ = _elo(g)
    g["neutral"] = (g.location == "Neutral").astype(int)

    log = _team_log(g)
    cols = ["pd5", "pf5", "pa5", "win10", "ats8"]
    for side, team_col in (("home", "home_team"), ("away", "away_team")):
        part = log[["game_id", "team"] + cols].rename(columns={c: f"{side}_{c}" for c in cols})
        g = g.merge(part, left_on=["game_id", team_col], right_on=["game_id", "team"], how="left").drop(columns="team")

    g["spread_home"] = g.spread_line              # > 0: home team favored
    g["indoor"] = g.roof.isin(["dome", "closed"]).astype(int)
    g.loc[g.indoor == 1, ["temp", "wind"]] = np.nan
    g["playoff"] = (g.game_type != "REG").astype(int)
    g["home_win"] = np.where(g.played, (g.home_score > g.away_score).astype(float), np.nan)
    return g


def team_state(g):
    """What the app needs to build features for a future game: the latest Elo,
    form, roof and division pairs, as of the last played game."""
    played = g[g.played]
    _, _, rating, last_season = _elo(played)
    current = int(played.season.max())
    for t in rating:  # carry ratings into a new season the way _elo would
        if last_season.get(t) != current:
            rating[t] = rating[t] * ELO_CARRY + ELO_MEAN * (1 - ELO_CARRY)
    log = _team_log(played)
    state = {}
    for team, rows in log.groupby("team"):
        rows = rows.sort_values("gameday")
        last = rows.tail(max(FORM_N, WIN_N, ATS_N))
        state[team] = {
            "elo": round(float(rating[team]), 2),
            "pd5": float(last.pd.tail(FORM_N).mean()),
            "pf5": float(last.pf.tail(FORM_N).mean()),
            "pa5": float(last.pa.tail(FORM_N).mean()),
            "win10": float(last.win.tail(WIN_N).mean()),
            "ats8": float(last.ats.tail(ATS_N).mean()),
            "last_game": rows.gameday.max().strftime("%Y-%m-%d"),
        }
    recent = played[played.season == current]
    roofs = recent.groupby("home_team").roof.agg(lambda s: s.mode().iat[0]).to_dict()
    for team, roof in roofs.items():
        if team in state:
            state[team]["indoor"] = int(roof in ("dome", "closed"))
    div_pairs = sorted({"|".join(sorted((h, a))) for h, a in recent.loc[recent.div_game == 1, ["home_team", "away_team"]].values})
    return {"as_of": played.gameday.max().strftime("%Y-%m-%d"), "season": current, "elo_hfa": ELO_HFA,
            "teams": state, "division_pairs": div_pairs}
