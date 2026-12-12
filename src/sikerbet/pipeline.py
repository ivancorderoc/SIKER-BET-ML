"""The model that ships: per-game features computed inside a scikit-learn Pipeline.

The app passes raw inputs (the line, the total, both Elos); `PregameFeatures` derives
the rest the same way at training and serving time (specs/data.md, DATA-4).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ELO_HFA = 48.0  # home-field advantage in Elo points

# Columns the caller provides. History columns (form, rest) may be absent when not used.
RAW_INPUTS = ["spread_home", "total_line", "elo_home", "elo_away", "neutral"]

DERIVED = {
    "home_implied": lambda X: (X.total_line + X.spread_home) / 2,
    "away_implied": lambda X: (X.total_line - X.spread_home) / 2,
    "elo_diff": lambda X: X.elo_home + np.where(X.neutral == 1, 0.0, ELO_HFA) - X.elo_away,
    "elo_prob": lambda X: 1 / (1 + 10 ** (-(X.elo_home + np.where(X.neutral == 1, 0.0, ELO_HFA) - X.elo_away) / 400)),
    "form_diff": lambda X: X.home_pd5 - X.away_pd5,
    "rest_diff": lambda X: X.home_rest - X.away_rest,
}

DEPLOYED_FEATURES = ["spread_home", "total_line", "home_implied", "away_implied", "elo_diff", "elo_prob"]


class PregameFeatures(BaseEstimator, TransformerMixin):
    """Adds the derived per-game features, then keeps `features` in that order."""

    def __init__(self, features=tuple(DEPLOYED_FEATURES)):
        self.features = features

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if "neutral" not in X:
            X["neutral"] = 0
        for name, fn in DERIVED.items():
            if name in self.features and name not in X:
                X[name] = fn(X)
        return X[list(self.features)]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.features, dtype=object)


def make_estimator(kind, params, seed=42):
    if kind == "logreg":
        return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("scale", StandardScaler()),
                         ("clf", LogisticRegression(C=params["C"], max_iter=2000))])
    if kind == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(random_state=seed, verbose=-1, n_jobs=2, subsample_freq=1, **params)
    if kind == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False, **params)
    raise ValueError(kind)


def build(kind, params, features=DEPLOYED_FEATURES):
    """PregameFeatures followed by the estimator: one object to fit, save and serve."""
    return Pipeline([("pregame", PregameFeatures(tuple(features))), ("model", make_estimator(kind, params))])
