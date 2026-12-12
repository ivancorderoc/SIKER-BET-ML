from flask import Flask, render_template, render_template_string, request

from sikerbet.predict import Release
from sikerbet.teams import NAMES as TEAMS

app = Flask(__name__)
release = Release()


def promo_page(error=None, values=None, status=200):
    return render_template("promo.html", teams=TEAMS, error=error, values=values or {},
                           as_of=release.as_of, games=release.this_week(),
                           games_updated=release.upcoming_updated), status


@app.route("/")
def home():
    return render_template("homepage.html")


@app.route("/result", methods=["POST"])
def predict():
    form = request.form
    home, away = form.get("team_home_encoded", ""), form.get("team_away_encoded", "")
    favorite = form.get("team_favorite_id_encoded", "")
    try:
        spread = float(form.get("Spread_favorite", ""))
        total = float(form.get("over_under_line", ""))
    except ValueError:
        return promo_page("Enter the point spread and the over/under line as numbers.", form, 400)
    if not (-30 <= spread <= 0 and 30 <= total <= 64):
        return promo_page("The spread goes from −30 to 0 and the over/under line from 30 to 64.", form, 400)
    try:
        p_home, details = release.predict_home_win(home, away, favorite, spread, total)
    except ValueError as err:
        return promo_page(str(err), form, 400)

    home_wins = p_home >= 0.5
    context = {
        "home": TEAMS[home], "away": TEAMS[away], "home_code": home, "away_code": away,
        "winner": TEAMS[home] if home_wins else TEAMS[away],
        "probability": round(100 * (p_home if home_wins else 1 - p_home)),
        "p_home": round(100 * p_home), "p_away": 100 - round(100 * p_home),
        "favorite": TEAMS.get(favorite, "No favorite"), "spread": spread,
        "details": details, "as_of": release.as_of,
        "injuries": release.injury_report(home, away), "injuries_updated": release.upcoming_updated,
    }
    if home_wins:
        return render_template("result-1.html", prediction="Home", **context)
    return render_template("result-2.html", prediction="Away", **context)


@app.route("/promo")
def promo():
    return promo_page()


@app.route("/about")
def about():
    return render_template("about.html")


NOT_FOUND = """{% extends "base.html" %}
{% block title %}SIKER-BET | Page not found{% endblock %}
{% block content %}
<section class="banner" aria-labelledby="notFound">
    <div class="container">
        <h1 id="notFound">Page not found</h1>
        <p class="lead">That page doesn’t exist.</p>
        <div class="actions"><a href="/" class="btn btn--primary">Back to the homepage</a></div>
    </div>
</section>
{% endblock %}"""


@app.errorhandler(404)
def not_found(e):
    return render_template_string(NOT_FOUND), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
