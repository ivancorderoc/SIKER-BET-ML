import re

import pytest


def chance(html):
    return int(re.search(r'class="odds__figure">(\d+)', html).group(1))


def test_valid_game_returns_a_pick(client, game):
    """PROD-1, APP-3, APP-6"""
    response = client.post("/result", data=game)
    assert response.status_code == 200
    html = response.data.decode()
    assert "Behind this pick" in html
    assert 50 <= chance(html) <= 100


def test_bigger_spread_means_more_confidence(client, game):
    """MODEL-7"""
    small = chance(client.post("/result", data={**game, "Spread_favorite": "-1"}).data.decode())
    big = chance(client.post("/result", data={**game, "Spread_favorite": "-14"}).data.decode())
    assert big > small


def test_favorite_flips_the_pick(client, game):
    """APP-3"""
    home_fav = client.post("/result", data={**game, "Spread_favorite": "-10"}).data.decode()
    away_fav = client.post("/result", data={**game, "Spread_favorite": "-10", "team_favorite_id_encoded": "KC"}).data.decode()
    assert "Buffalo Bills" in re.search(r'id="pickCall">([^<]+)', home_fav).group(1)
    assert "Kansas City Chiefs" in re.search(r'id="pickCall">([^<]+)', away_fav).group(1)


@pytest.mark.parametrize("change, message", [
    ({"team_away_encoded": "BUF"}, "two different teams"),
    ({"team_favorite_id_encoded": "MIA"}, "The favorite has to be"),
    ({"Spread_favorite": "abc"}, "as numbers"),
    ({"Spread_favorite": "-45"}, "0 to 30 points"),
    ({"over_under_line": "80"}, "from 25 to 70"),
    ({"team_home_encoded": "XXX"}, "Unknown team"),
])
def test_bad_input_returns_the_form_with_an_error(client, game, change, message):
    """APP-4"""
    response = client.post("/result", data={**game, **change})
    assert response.status_code == 400
    assert message in response.data.decode()
    assert b'name="Spread_favorite"' in response.data  # the form is shown again


def test_missing_fields_do_not_crash(client):
    """APP-5"""
    assert client.post("/result", data={}).status_code == 400
