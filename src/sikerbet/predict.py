"""The app's entry point: load a release from models/ and predict one game.

The release is three files written by sikerbet.train and sikerbet.upcoming:
model.joblib (the pipeline), team_state.json (each team's Elo) and, optionally,
upcoming.json (this week's games). The app passes raw inputs only (DATA-4).
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from . import MODELS_DIR


class Release:
    def __init__(self, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        self.bundle = joblib.load(models_dir / "model.joblib")
        state = json.loads((models_dir / "team_state.json").read_text())
        self.teams = state["teams"]
        self.as_of = state["as_of"]
        self.upcoming = self._load_upcoming(models_dir / "upcoming.json")
        self.upcoming_updated = self.upcoming.get("generated", "")[:10]

    @staticmethod
    def _load_upcoming(path):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            return {"games": []}

    # ------------------------------------------------------------ one game

    def predict_home_win(self, home, away, favorite, spread, total):
        """Returns (home win probability, the numbers behind it).

        home, away, favorite: team codes ('PICK' for no favorite).
        spread: the favorite's line, 0 or negative (e.g. -3.5). total: the over/under line."""
        if home not in self.teams or away not in self.teams:
            raise ValueError("Unknown team.")
        if home == away:
            raise ValueError("Pick two different teams.")
        if favorite not in (home, away, "PICK"):
            raise ValueError("The favorite has to be the home team, the away team or pick’em.")

        points = abs(float(spread))
        raw = pd.DataFrame([{
            "spread_home": points if favorite == home else -points if favorite == away else 0.0,
            "total_line": float(total),
            "elo_home": self.teams[home]["elo"],
            "elo_away": self.teams[away]["elo"],
            "neutral": 0,
        }])
        pipe = self.bundle["model"]
        p_home = float(pipe.predict_proba(raw)[0, 1])
        derived = pipe.named_steps["pregame"].transform(raw).iloc[0]
        details = {
            "spread_home": float(raw.spread_home.iat[0]), "total": float(raw.total_line.iat[0]),
            "home_implied": float(derived["home_implied"]), "away_implied": float(derived["away_implied"]),
            "elo_home": self.teams[home]["elo"], "elo_away": self.teams[away]["elo"],
            "elo_diff": float(derived["elo_diff"]), "elo_prob": float(derived["elo_prob"]),
        }
        return p_home, details

    # ------------------------------------------------------------ this week's games

    @staticmethod
    def _kickoff(game):
        """'Sun 13 Dec, 1:00 pm ET' from the nflverse date and Eastern kickoff time."""
        day = datetime.strptime(game["gameday"], "%Y-%m-%d")
        try:
            t = datetime.strptime(game.get("gametime_et") or "", "%H:%M")
            clock = t.strftime("%I:%M %p").lstrip("0").lower() + " ET"
        except ValueError:
            clock = ""
        return f"{day:%a} {day.day} {day:%b}" + (f", {clock}" if clock else "")

    def this_week(self):
        """The current NFL week's games that have a line, ready for the form."""
        games = []
        for g in self.upcoming.get("games", []):
            if g.get("spread") is None or g.get("total") is None or g.get("favorite") is None:
                continue
            games.append({**g, "kickoff": self._kickoff(g),
                          "qb_flag": any(g["injuries"][s]["qb"] for s in ("home", "away"))})
        return games

    def injury_report(self, home, away):
        """The injury note for this matchup if it is on this week's schedule, else None."""
        for g in self.upcoming.get("games", []):
            if g["home"] == home and g["away"] == away:
                return g["injuries"]
        return None
