"""Siker-bet: NFL winner picks from the betting line and Elo ratings.

Modules
    data       load and download nflverse games
    features   history-based features (Elo, form) and context, per game
    pipeline   PregameFeatures and the scikit-learn pipeline that ships
    train      training, search, evaluation and release gates
    injuries   injury reports, starters, usual quarterbacks
    upcoming   this week's games for the app
    predict    the app's entry point: load a release, predict a game
    teams      team codes and names
"""
from pathlib import Path
import os

REPO = Path(os.environ.get("SIKERBET_HOME", Path(__file__).resolve().parents[2]))
DATA_DIR = REPO / "data"
MODELS_DIR = REPO / "models"
GAMES_CSV = DATA_DIR / "nflverse_games.csv"
