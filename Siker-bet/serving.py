"""Builds the model's features for one game and returns the home team's win probability.

The model (model/model_v2.joblib) is trained in the ML_NFL_BET repo (src/train_v2.py).
It reads the betting lines the user enters plus each team's Elo rating, taken from
model/team_state.json (ratings as of the last game in the training data).
"""
import json
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).parent / "model"
_bundle = joblib.load(MODEL_DIR / "model_v2.joblib")
_state = json.loads((MODEL_DIR / "team_state.json").read_text())

FEATURES = _bundle["features"]
STATE_AS_OF = _state["as_of"]
ELO_HFA = _state["elo_hfa"]


def predict_home_win(home, away, favorite, spread, total):
    """Returns (home win probability, the numbers behind it).

    home, away, favorite: team codes ('PICK' for no favorite).
    spread: the favorite's line, 0 or negative (e.g. -3.5). total: the over/under line."""
    teams = _state["teams"]
    if home not in teams or away not in teams:
        raise ValueError("Unknown team.")
    if home == away:
        raise ValueError("Pick two different teams.")
    if favorite not in (home, away, "PICK"):
        raise ValueError("The favorite has to be the home team, the away team or pick’em.")

    points = abs(float(spread))
    spread_home = points if favorite == home else -points if favorite == away else 0.0
    total = float(total)
    elo_diff = teams[home]["elo"] + ELO_HFA - teams[away]["elo"]
    row = {
        "spread_home": spread_home,
        "total_line": total,
        "home_implied": (total + spread_home) / 2,
        "away_implied": (total - spread_home) / 2,
        "elo_diff": elo_diff,
        "elo_prob": 1 / (1 + 10 ** (-elo_diff / 400)),
    }
    X = pd.DataFrame([row])[FEATURES]
    p_home = float(_bundle["model"].predict_proba(X)[0, 1])
    details = {
        "spread_home": spread_home, "total": total,
        "home_implied": row["home_implied"], "away_implied": row["away_implied"],
        "elo_home": teams[home]["elo"], "elo_away": teams[away]["elo"],
        "elo_diff": elo_diff, "elo_prob": row["elo_prob"],
    }
    return p_home, details


# ---------------------------------------------------------------- this week's games

def _load_upcoming():
    path = MODEL_DIR / "upcoming.json"
    if not path.exists():
        return {"games": []}
    try:
        return json.loads(path.read_text())
    except ValueError:
        return {"games": []}


_upcoming = _load_upcoming()
UPCOMING_UPDATED = _upcoming.get("generated", "")[:10]


def _kickoff(game):
    """'Sun 13 Dec · 1:00 pm ET' from the nflverse date and Eastern kickoff time."""
    from datetime import datetime

    day = datetime.strptime(game["gameday"], "%Y-%m-%d")
    try:
        t = datetime.strptime(game.get("gametime_et") or "", "%H:%M")
        clock = t.strftime("%I:%M %p").lstrip("0").lower() + " ET"
    except ValueError:
        clock = ""
    return f"{day:%a} {day.day} {day:%b}" + (f", {clock}" if clock else "")


def this_week():
    """The current NFL week's games that have a line, ready for the form."""
    games = []
    for g in _upcoming.get("games", []):
        if g.get("spread") is None or g.get("total") is None or g.get("favorite") is None:
            continue
        games.append({**g, "kickoff": _kickoff(g),
                      "qb_flag": any(g["injuries"][s]["qb"] for s in ("home", "away"))})
    return games


def injury_report(home, away):
    """The injury note for this matchup if it is on this week's schedule, else None."""
    for g in _upcoming.get("games", []):
        if g["home"] == home and g["away"] == away:
            return g["injuries"]
    return None
