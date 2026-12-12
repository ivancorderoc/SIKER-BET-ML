<h1 align="center">SIKER-BET</h1>

<p align="center">
  <img src="docs/cover.jpg" alt="Siker-bet logo"/>
</p>

<p align="center"><a href="https://siker-bet-nnza.onrender.com">siker-bet-nnza.onrender.com</a></p>

Siker-bet gives NFL fans a pick for a game, home or away, with the chance the model gives it. It started as a machine learning project and is built as a concept product for NFL fans in Europe. "Siker" is Hungarian for "success".

This repo holds everything: the specs, the `sikerbet` package (data, features, model, training), the Flask app, the experiments and the tests. The first version and its notebooks stay in [ML_NFL_BET](https://github.com/ivancorderoc/ML_NFL_BET) for reference.

## How it works

A scikit-learn `Pipeline` reads the betting line, the over/under and both teams' Elo ratings. Its first step, `PregameFeatures`, works out each team's implied points and the Elo gap, so the app and the training code compute them the same way. A logistic regression returns the home team's chance to win.

Trained on 2002–2019 and tested on the 2020–2026 seasons (1,881 games):

| | Accuracy | Log loss |
| --- | --- | --- |
| Always pick the home team | 53.7 % | 0.693 |
| Always pick the betting favorite | 66.7 % | 0.636 |
| This model | 66.7 % | 0.608 |

These figures come from `models/report.json`, and the site reads them from there too. Calibration on the test seasons: slope 1.03, expected calibration error 0.03, so a 70 % pick wins about 70 % of the time.

It matches the betting favorite rather than beating it: the bookmakers' line already holds most of what public data says. What the model adds is a probability for each game. The first version used `total_points`, the final score of the game it predicted; on the same test seasons it reached 60.4 %.

`experiments/` answers the side questions (rest days, kickoff slot, injuries, team encoding, Optuna, synthetic data) with numbers.

## Specs first

Every change starts in [`specs/`](specs/README.md). Each requirement has an ID (`DATA-1`, `MODEL-6`…), the test that proves it names the ID, and `tests/test_specs.py` fails if a requirement has no test and no "(untested: why)" note.

## Run it

Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                                   # app, training stack, pytest and ruff, from uv.lock
uv run gunicorn --chdir app app:app --bind 127.0.0.1:8000  # the site
uv run pytest                                             # app, release and spec tests
uv run ruff check src app tests experiments
```

Training and the weekly data:

```bash
uv run python -m sikerbet.train --refresh --promote   # download and validate games, train, release to models/ if the gates pass
uv run python -m sikerbet.upcoming                    # this week's games and injury notes -> models/upcoming.json
uv run --group experiments python experiments/synthetic_data.py
```

`--promote` copies the candidate from `models/candidate/` into `models/` only if it passes the release gates in [specs/model.md](specs/model.md): at least 64 % on the test seasons, within a point of the favorite, probabilities inside (0, 1) and rising with the spread, calibrated (slope within 0.15 of 1), and no worse than the release it replaces.

## Structure

```
specs/            what the product, data, model, app and operations must do
src/sikerbet/     the package
  features.py       history features (Elo, form) and context
  pipeline.py       PregameFeatures and the model that ships
  train.py          search (Optuna), evaluation, release gates
  injuries.py       injury reports, starters, usual quarterbacks
  upcoming.py       this week's games for the app
  predict.py        Release: what the app loads and calls
app/              Flask: app.py, templates/, static/
models/           the release: model.joblib, team_state.json, upcoming.json, report.json
data/             nflverse games snapshot
experiments/      side questions, answered
docs/             the README cover
tests/            one file per area; docstrings name the spec IDs
```

## Deploy

`render.yaml` is a Render Blueprint: a Python web service that runs `uv sync --locked --no-dev` (the app's runtime only: Flask, gunicorn, scikit-learn and the package) and starts `gunicorn --chdir app app:app`. A push to `main` redeploys once the GitHub checks pass. A scheduled job retrains on Tuesdays and refreshes this week's games on Wednesdays, Fridays and Sundays ([specs/ops.md](specs/ops.md)).

Over-18s only. A prediction is never a guarantee.
