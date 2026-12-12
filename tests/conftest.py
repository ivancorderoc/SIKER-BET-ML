import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import app as siker  # noqa: E402


@pytest.fixture
def client():
    siker.app.config.update(TESTING=True)
    return siker.app.test_client()


@pytest.fixture
def release():
    return siker.release


@pytest.fixture
def game():
    """A valid form submission: Buffalo at home, favored by 3."""
    return {
        "Spread_favorite": "-3", "over_under_line": "45",
        "team_home_encoded": "BUF", "team_away_encoded": "KC", "team_favorite_id_encoded": "BUF",
    }
