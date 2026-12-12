"""The app's entry point: load a release from models/ and predict one game.

The release is three files written by sikerbet.train and sikerbet.upcoming:
model.joblib (the pipeline), team_state.json (each team's Elo) and, optionally,
upcoming.json (this week's games). The app passes raw inputs only (DATA-4).
"""
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd

from . import MODELS_DIR
from .pipeline import ELO_HFA

SPREAD_RANGE = (-30.0, 0.0)   # APP-4: the favorite's line
TOTAL_RANGE = (25.0, 70.0)    # APP-4: real NFL totals have gone as low as 28.5
STALE_AFTER = timedelta(days=8)  # APP-2: an upcoming.json older than this is not "this week"


class Release:
    def __init__(self, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        self.bundle = joblib.load(models_dir / "model.joblib")
        state = json.loads((models_dir / "team_state.json").read_text())
        self.teams = state["teams"]
        self.as_of = state["as_of"]
        # DATA-4: the ratings must have been built with the home edge the pipeline applies
        if state.get("elo_hfa", ELO_HFA) != ELO_HFA:
            raise ValueError(f"team_state.json uses a home edge of {state['elo_hfa']}, the pipeline {ELO_HFA}")
        self.report = json.loads((models_dir / "report.json").read_text())
        self.facts = self._facts(self.report, self.bundle)
        self.upcoming = self._load_upcoming(models_dir / "upcoming.json")
        self.upcoming_updated = self.upcoming.get("generated", "")[:10]

    @staticmethod
    def _facts(report, bundle):
        """PROD-3: the numbers the site quotes, from the deployed release's report."""
        kind = bundle["kind"]
        pct = lambda x: f"{100 * x:.1f} %"  # noqa: E731
        names = {"logreg": "logistic regression", "lgbm": "LightGBM model", "catboost": "CatBoost model"}
        return {
            "accuracy": pct(report["test"][kind]["accuracy"]),
            "favorite": pct(report["baselines"]["betting favorite"]["accuracy"]),
            "home": pct(report["baselines"]["always home"]["accuracy"]),
            "test_seasons": f"{report['split']['test_from']}–{report['split']['data_until'][:4]}",
            "train_from": report["split"]["train"][0],
            "trained_until": bundle["trained_until"],
            "name": names.get(kind, kind),
            "version": bundle.get("version", ""),
        }

    @staticmethod
    def _load_upcoming(path):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            return {"games": []}

    # ------------------------------------------------------------ one game

    def predict_home_win(self, home, away, favorite, spread, total, neutral=False):
        """Returns (home win probability, the numbers behind it).

        home, away, favorite: team codes ('PICK' for no favorite).
        spread: the favorite's line, 0 or negative (e.g. -3.5). total: the over/under line.
        neutral: the game is at a neutral site (no home edge in the Elo gap)."""
        if home not in self.teams or away not in self.teams:
            raise ValueError("Unknown team.")
        if home == away:
            raise ValueError("Pick two different teams.")
        if favorite not in (home, away, "PICK"):
            raise ValueError("The favorite has to be the home team, the away team or pick’em.")
        spread, total = float(spread), float(total)
        if not (SPREAD_RANGE[0] <= spread <= SPREAD_RANGE[1] and TOTAL_RANGE[0] <= total <= TOTAL_RANGE[1]):
            raise ValueError("The favorite gives 0 to 30 points and the over/under line goes from 25 to 70.")
        if favorite == "PICK" and spread != 0:
            raise ValueError("A pick’em game has no spread: enter 0, or choose the favorite.")
        if favorite != "PICK" and spread == 0:
            raise ValueError("A spread of 0 means pick’em: choose “Pick’em, no favorite”.")

        points = abs(float(spread))
        raw = pd.DataFrame([{
            "spread_home": points if favorite == home else -points if favorite == away else 0.0,
            "total_line": float(total),
            "elo_home": self.teams[home]["elo"],
            "elo_away": self.teams[away]["elo"],
            "neutral": int(bool(neutral)),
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

    def _current_games(self, today=None):
        """APP-2: games not yet played, from a file no older than STALE_AFTER."""
        today = today or date.today()
        generated = self.upcoming.get("generated", "")
        try:
            if today - datetime.fromisoformat(generated).date() > STALE_AFTER:
                return []
        except ValueError:
            return []
        return [g for g in self.upcoming.get("games", []) if g.get("gameday", "") >= today.isoformat()]

    def this_week(self, today=None):
        """The current NFL week's games that have a line, ready for the form."""
        games = []
        for g in self._current_games(today):
            if g.get("spread") is None or g.get("total") is None or g.get("favorite") is None:
                continue
            games.append({**g, "kickoff": self._kickoff(g),
                          "qb_flag": any(g["injuries"][s]["qb"] for s in ("home", "away"))})
        return games

    def injury_report(self, home, away, today=None):
        """The injury note for this matchup if it is on this week's schedule, else None."""
        for g in self._current_games(today):
            if g["home"] == home and g["away"] == away:
                return g["injuries"]
        return None
