<h1 align="center">SIKER-BET</h1>

<p align="center">
  <img src="Siker-bet/static/images/cover.png" alt="Siker-bet logo"/>
</p>

<p align="center"><a href="https://siker-bet-nnza.onrender.com">siker-bet-nnza.onrender.com</a></p>

Siker-bet is a Flask app that predicts the winner of an NFL game, home or away, from the betting line and the teams. It started as a machine learning project and is built as a concept product for NFL fans in Europe.

"Siker" is Hungarian for "success".

## How it works

The model is a logistic regression trained on NFL games from 2002 to 2026 ([nflverse](https://github.com/nflverse/nfldata) data). It reads six features, all known before kickoff:

| Feature | Where it comes from |
| --- | --- |
| Point spread, from the home team's side | the form (favorite and line) |
| Over/under line | the form |
| Implied points for each team | (total ± spread) / 2 |
| Elo difference and Elo win probability | `model/team_state.json`, ratings after every game since 1999 |

It returns the home team's win probability. Training, tuning and the full evaluation live in [ML_NFL_BET](https://github.com/ivancorderoc/ML_NFL_BET) (`src/train_v2.py`).

### How good it is

Trained on 2002–2019 and tested on the 2020–2026 seasons (1,881 games):

| | Accuracy | Log loss |
| --- | --- | --- |
| Always pick the home team | 53.7 % | 0.693 |
| Always pick the betting favorite | 66.7 % | |
| This model | 66.7 % | 0.608 |

It matches the betting favorite rather than beating it: the bookmakers' line already holds most of what public data says. What the model adds is a calibrated probability for each game.

The first version of the model used `total_points`, the final score of the game it was predicting. That column is gone; on the same test seasons that version reached 60.4 %.

### This week's games

The form page lists the current NFL week's games with the nflverse spread and total, so a fan can pick one instead of typing the line. The pick page adds an injury note for those games: a change at quarterback and starters listed Out, Doubtful or Questionable. It comes from `model/upcoming.json`, written by `upcoming.py` in ML_NFL_BET. The model does not read injuries; the line already prices them in.

### Keeping it current

`model/team_state.json` holds each team's Elo as of the last game in the training data (the date is in the file and on the result page). Run `python train_v2.py --refresh` in ML_NFL_BET (it downloads the latest games with nflreadpy) and copy `model_v2.joblib` and `team_state.json` into `Siker-bet/model/`. Run `python upcoming.py` a few times a week and copy `upcoming.json` the same way.

## Run it locally

Python 3.11:

```bash
cd Siker-bet
pip install -r requirements.txt
python app.py            # http://localhost:8000
```

## Tests

```bash
cd Siker-bet
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q tests
```

They cover the pages, the 404, the prediction form (valid picks and every validation error) and the feature building in `serving.py`. GitHub Actions runs them on every push and pull request (`.github/workflows/tests.yml`).

## Deploy

`render.yaml` deploys `Siker-bet/` on Render as a Python web service with gunicorn (`gunicorn app:app --bind 0.0.0.0:$PORT`). Every push to `main` redeploys it.

## Structure

```
Siker-bet/
  app.py              Flask routes and the prediction
  serving.py          builds the features for one game
  model/              model_v2.joblib (the model), team_state.json (Elo per team)
  templates/          base.html and one template per page
  static/css/         tokens.css (colours, type, spacing), base.css, style.css
  static/fonts/       Mona Sans, self-hosted (SIL Open Font License)
```

Over-18s only. A prediction is never a guarantee.
