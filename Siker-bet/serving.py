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
