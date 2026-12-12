import pytest


@pytest.mark.parametrize("path", ["/", "/about", "/promo"])
def test_pages_load(client, path):
    assert client.get(path).status_code == 200


def test_unknown_url_is_a_404_not_a_500(client):
    response = client.get("/this-page-does-not-exist")
    assert response.status_code == 404
    assert b"Page not found" in response.data


def test_every_page_links_the_age_gate(client):
    for path in ("/", "/about", "/promo"):
        assert b"data-age-gate" in client.get(path).data


def test_static_files_referenced_by_the_base_template_exist(client):
    for path in ("/static/css/style.css", "/static/css/tokens.css", "/static/css/base.css",
                 "/static/js/script-box.js", "/static/fonts/mona-sans-wdth.woff2", "/static/images/favicon.svg"):
        assert client.get(path).status_code == 200, path


def test_this_weeks_games_are_listed_with_their_lines(client):
    import serving
    html = client.get("/promo").data.decode()
    games = serving.this_week()
    if not games:
        assert "This week’s games" not in html
        return
    assert "This week’s games" in html
    g = games[0]
    assert f'value="{g["home"]}"' in html and f'value="{g["away"]}"' in html


def test_a_game_card_posts_a_valid_pick(client):
    import serving
    for g in serving.this_week():
        r = client.post("/result", data={"Spread_favorite": g["spread"], "over_under_line": g["total"],
                                         "team_home_encoded": g["home"], "team_away_encoded": g["away"],
                                         "team_favorite_id_encoded": g["favorite"]})
        assert r.status_code == 200, g["game_id"]
        assert b"Injury report" in r.data
