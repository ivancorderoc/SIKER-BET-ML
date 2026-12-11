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
