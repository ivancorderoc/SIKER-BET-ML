"""Error pages, security headers, escaping and the responsible-gambling notices."""
import re

import pytest


def test_get_result_redirects_to_the_form(client):
    """APP-9"""
    response = client.get("/result")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/promo")


def test_wrong_method_is_a_405_page_in_the_layout(client):
    """APP-9"""
    response = client.post("/about")
    assert response.status_code == 405
    assert b"Not affiliated with the NFL" in response.data  # the site footer, so the layout


def test_a_crash_is_a_500_page_and_is_logged(client, release, game, monkeypatch, caplog):
    """APP-9"""
    def boom(*args, **kwargs):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(release, "predict_home_win", boom)
    import app as siker
    siker.app.config.update(PROPAGATE_EXCEPTIONS=False, TESTING=False)
    try:
        response = client.post("/result", data=game)
    finally:
        siker.app.config.update(TESTING=True)
    assert response.status_code == 500
    assert b"Not affiliated with the NFL" in response.data
    assert b"model exploded" not in response.data  # no traceback to the visitor
    assert "model exploded" in caplog.text


@pytest.mark.parametrize("path", ["/", "/promo", "/about", "/missing"])
def test_security_headers_on_every_response(client, path):
    """APP-10"""
    headers = client.get(path).headers
    csp = headers["Content-Security-Policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert "frame-ancestors 'none'" in csp
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert "Referrer-Policy" in headers


@pytest.mark.parametrize("path", ["/", "/promo", "/about"])
def test_no_inline_scripts_or_handlers(client, path):
    """APP-10: the CSP forbids them, so they would silently break"""
    html = client.get(path).data.decode()
    assert not re.search(r"\son[a-z]+=", html)
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html)


def test_user_input_is_escaped(client, game):
    """APP-10"""
    probe = '<script>alert("x")</script>'
    for field in ("team_home_encoded", "team_favorite_id_encoded", "Spread_favorite", "over_under_line"):
        response = client.post("/result", data={**game, field: probe})
        assert response.status_code == 400
        assert probe.encode() not in response.data
    # the number fields are echoed back into the form, escaped
    assert b"&lt;script&gt;" in client.post("/result", data={**game, "Spread_favorite": probe}).data


@pytest.mark.parametrize("path", ["/", "/promo", "/about", "/missing"])
def test_every_page_links_help_and_disclaims_the_nfl(client, path):
    """PROD-7"""
    html = client.get(path).data.decode()
    assert 'href="https://www.jugarbien.es"' in html
    assert "Not affiliated with the NFL or its teams." in html


def test_the_age_refusal_links_help(client):
    """PROD-7"""
    html = client.get("/").data.decode()
    refusal = html[html.index('id="ageRefusal"'):]
    refusal = refusal[:refusal.index("</div>")]
    assert "jugarbien.es" in refusal


def test_the_age_gate_script_binds_every_button(client):
    """PROD-5: each data-age action in the dialog has a handler in script-box.js"""
    from pathlib import Path
    html = client.get("/").data.decode()
    js = (Path(__file__).resolve().parents[1] / "app" / "static" / "js" / "script-box.js").read_text()
    actions = set(re.findall(r'data-age="([a-z]+)"', html))
    assert actions == {"yes", "no", "close"}
    for action in actions:
        assert re.search(rf"\b{action}:\s*\w+", js)
    assert "data-age-gate" in js and "window.location.href = '/promo'" in js
