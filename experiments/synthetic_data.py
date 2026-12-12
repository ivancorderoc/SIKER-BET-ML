"""Does synthetic data help? SMOTE, a jittered copy and column-shuffled rows, against real games only.

Same split as sikerbet.train (train to 2019, test 2020 onward), the deployed features and model.
Needs imbalanced-learn (the `experiments` dependency group).

Run from the repo root: uv run --group experiments python experiments/synthetic_data.py
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

from sikerbet import GAMES_CSV
from sikerbet import features as F
from sikerbet import train as T
from sikerbet.pipeline import DEPLOYED_FEATURES, PregameFeatures, make_estimator

RNG = 42
g = F.build(F.load_games(GAMES_CSV))
d = g[g.played & (g.home_score != g.away_score) & (g.season >= 2002)]
train, test = d[d.season < 2020], d[d.season >= 2020]
pre = PregameFeatures(tuple(DEPLOYED_FEATURES))
Xtr, Xte = pre.transform(train), pre.transform(test)
Xfill = Xtr.fillna(Xtr.median())
rng = np.random.default_rng(RNG)

variants = {"real data only": (Xtr, train.home_win)}
variants["SMOTE to 50/50"] = SMOTE(random_state=RNG).fit_resample(Xfill, train.home_win)
jitter = Xfill + rng.normal(0, 1, Xfill.shape) * Xfill.std().values * 0.15
variants["real + jittered copy"] = (pd.concat([Xtr, jitter]), pd.concat([train.home_win, train.home_win]))
shuffled = Xfill.apply(lambda c: rng.permutation(c.values))
variants["real + column-shuffled rows"] = (pd.concat([Xtr, shuffled]),
                                           pd.concat([train.home_win, pd.Series(rng.permutation(train.home_win.values))]))

print(f"{'training data':30s} {'test acc':>9s} {'log loss':>9s}")
for name, (X, y) in variants.items():
    m = make_estimator("logreg", {"C": 0.1}).fit(X, y)
    r = T.metrics(test.home_win, m.predict_proba(Xte)[:, 1])
    print(f"{name:30s} {r['accuracy']:9.3f} {r['log_loss']:9.4f}")
