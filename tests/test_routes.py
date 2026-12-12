import pytest


@pytest.mark.parametrize("path", ["/", "/about", "/promo"])
def test_pages_load(client, path):
    """APP-1"""
    assert client.get(path).status_code == 200


def test_unknown_url_is_a_404_not_a_500(client):
    """APP-1"""
    response = client.get("/this-page-does-not-exist")
    assert response.status_code == 404
    assert b"Page not found" in response.data


def test_every_page_links_the_age_gate(client):
    """PROD-5"""
    for path in ("/", "/about", "/promo"):
        assert b"data-age-gate" in client.get(path).data


def test_static_files_referenced_by_the_base_template_exist(client):
    """APP-1"""
    for path in ("/static/css/style.css", "/static/css/tokens.css", "/static/css/base.css",
                 "/static/js/script-box.js", "/static/fonts/mona-sans-wdth.woff2", "/static/images/favicon.svg"):
        assert client.get(path).status_code == 200, path


def test_this_weeks_games_are_listed_with_their_lines(client, release):
    """APP-2"""
    html = client.get("/promo").data.decode()
    games = release.this_week()
    if not games:
        assert "This week’s games" not in html
        return
    assert "This week’s games" in html
    g = games[0]
    assert f'value="{g["home"]}"' in html and f'value="{g["away"]}"' in html


def test_a_game_card_posts_a_valid_pick(client, release):
    """APP-2, APP-7"""
    for g in release.this_week():
        r = client.post("/result", data={"Spread_favorite": g["spread"], "over_under_line": g["total"],
                                         "team_home_encoded": g["home"], "team_away_encoded": g["away"],
                                         "team_favorite_id_encoded": g["favorite"]})
        assert r.status_code == 200, g["game_id"]
        assert b"Injury report" in r.data


def test_every_page_says_over_18_and_no_guarantee(client):
    """PROD-2"""
    for path in ("/", "/about", "/promo", "/nowhere"):
        html = client.get(path).data.decode()
        assert "Over-18s only" in html and "never a guarantee" in html, path


def test_no_page_claims_what_the_product_cannot_back(client, game):
    """PROD-4"""
    pages = [client.get(p).data.decode().lower() for p in ("/", "/about", "/promo")]
    pages.append(client.post("/result", data=game).data.decode().lower())
    for banned in ("leading company", "beat the bookmakers", "beats the bookmakers", "guaranteed", "testimonial",
                   "go-to platform", "customers say"):
        assert all(banned not in html for html in pages), banned


def test_technical_detail_is_folded_on_the_pick(client, game):
    """PROD-6, APP-6: Elo and the spread breakdown sit inside <details>, after the pick."""
    html = client.post("/result", data=game).data.decode()
    fold = html.index('<details class="behind">')
    assert html.index('id="pickCall"') < fold
    assert html.index("Elo,") > fold and html.index("Implied points") > fold


def test_ci_runs_the_whole_suite():
    """OPS-1"""
    from pathlib import Path
    wf = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "tests.yml").read_text()
    assert "pytest" in wf and "push:" in wf and "pull_request" in wf and "uv sync --locked" in wf and "ruff check" in wf
