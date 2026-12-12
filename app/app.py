"""Siker-bet web app (specs/app.md). Run: gunicorn --chdir app app:app"""
import logging
import re

from flask import Flask, redirect, render_template, render_template_string, request, url_for

from sikerbet.predict import SPREAD_RANGE, TOTAL_RANGE, Release
from sikerbet.teams import NAMES as TEAMS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = Flask(__name__)
release = Release()

# APP-10: a strict policy for scripts; inline styles stay allowed for the split bar's widths
SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                "img-src 'self' data:; font-src 'self'; frame-ancestors 'none'; "
                                "base-uri 'none'; form-action 'self'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "X-Frame-Options": "DENY",
}


@app.after_request
def security_headers(response):
    response.headers.update(SECURITY_HEADERS)
    return response


@app.context_processor
def model_facts():
    """PROD-3: every figure the site states about the model comes from the release's report."""
    return {"model": release.facts}


def promo_page(error=None, values=None, status=200):
    return render_template("promo.html", teams=TEAMS, error=error, values=values or {},
                           as_of=release.as_of, games=release.this_week(),
                           games_updated=release.upcoming_updated,
                           spread_range=SPREAD_RANGE, total_range=TOTAL_RANGE), status


@app.route("/")
def home():
    return render_template("homepage.html")


@app.route("/result", methods=["GET"])
def result_without_a_game():
    """APP-9: a refresh or a shared link to /result lands on the form, not on a 405."""
    return redirect(url_for("promo"))


NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?", re.ASCII)


def number(text):
    """'3,5', '−3.5' or '-3.5' -> float. A decimal comma and a typographic minus are accepted;
    anything else (1e1, 1_0, nan, inf, other digit scripts) is not a number here."""
    cleaned = text.strip().replace(",", ".").replace("−", "-").replace("–", "-")
    if not NUMBER.fullmatch(cleaned):
        raise ValueError(text)
    return float(cleaned)


@app.route("/result", methods=["POST"])
def predict():
    form = request.form
    home, away = form.get("team_home_encoded", ""), form.get("team_away_encoded", "")
    favorite = form.get("team_favorite_id_encoded", "")
    neutral = form.get("neutral") == "1"
    try:
        # APP-4: the points the favorite gives, typed with or without a minus (iOS's decimal pad has none)
        spread = -abs(number(form.get("Spread_favorite", "")))
        total = number(form.get("over_under_line", ""))
    except ValueError:
        return promo_page("Enter the point spread and the over/under line as numbers.", form, 400)
    try:
        p_home, details = release.predict_home_win(home, away, favorite, spread, total, neutral=neutral)
    except ValueError as err:
        return promo_page(str(err), form, 400)

    home_wins = p_home >= 0.5
    context = {
        "home": TEAMS[home], "away": TEAMS[away], "home_code": home, "away_code": away,
        "winner": TEAMS[home] if home_wins else TEAMS[away],
        "probability": round(100 * (p_home if home_wins else 1 - p_home)),
        "p_home": round(100 * p_home), "p_away": 100 - round(100 * p_home),
        "favorite": TEAMS.get(favorite, "No favorite"), "spread": spread, "neutral": neutral,
        "details": details, "as_of": release.as_of,
        "injuries": release.injury_report(home, away), "injuries_updated": release.upcoming_updated,
    }
    return render_template("result.html", prediction="Home" if home_wins else "Away", **context)


@app.route("/promo")
def promo():
    return promo_page()


@app.route("/about")
def about():
    return render_template("about.html")


ERROR_PAGE = """{% extends "base.html" %}
{% block title %}SIKER-BET | {{ title }}{% endblock %}
{% block content %}
<section class="banner" aria-labelledby="errorTitle">
    <div class="container">
        <h1 id="errorTitle">{{ title }}</h1>
        <p class="lead">{{ text }}</p>
        <div class="actions"><a href="/" class="btn btn--primary">Back to the homepage</a></div>
    </div>
</section>
{% endblock %}"""


@app.errorhandler(404)
def not_found(e):
    return render_template_string(ERROR_PAGE, title="Page not found", text="That page doesn’t exist."), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return render_template_string(ERROR_PAGE, title="Page not found", text="That page doesn’t exist."), 405


@app.errorhandler(500)
def server_error(e):
    app.logger.exception("Unhandled error on %s", request.path)
    return render_template_string(ERROR_PAGE, title="Something went wrong",
                                  text="We couldn’t make that pick. Try again in a minute."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
