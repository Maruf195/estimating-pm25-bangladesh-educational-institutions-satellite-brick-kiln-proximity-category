"""Data loading, preprocessing and the six regression models."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from . import config as cfg

LINEAR_MODELS = ("linear", "lasso")


def load_data(path=cfg.DATA_PATH):
    return pd.read_csv(path)


def get_xy(df, feature_set):
    spec = cfg.FEATURE_SETS[feature_set]
    return df[spec["numeric"] + spec["categorical"]], df[cfg.TARGET]


def make_folds():
    """The same shuffled folds are used for every model and feature set."""
    return KFold(n_splits=cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)


def _regressor(name, params):
    if name == "linear":
        return LinearRegression(**params)
    if name == "lasso":
        return Lasso(max_iter=10000, random_state=cfg.SEED, **params)
    if name == "svr":
        return SVR(kernel="rbf", **params)
    if name == "mlp":
        return MLPRegressor(max_iter=1000, random_state=cfg.SEED, **params)
    if name == "rf":
        return RandomForestRegressor(random_state=cfg.SEED, n_jobs=-1, **params)
    if name == "gb":
        return GradientBoostingRegressor(random_state=cfg.SEED, **params)
    raise ValueError(f"Unknown model: {name}")


def make_model(name, feature_set, settings="paper"):
    """Preprocessing and regressor in one pipeline.

    The scaler and encoder sit inside the pipeline, so cross-validation refits
    them on the training folds only.
    """
    spec = cfg.FEATURE_SETS[feature_set]
    steps = [("num", StandardScaler(), spec["numeric"])]
    if spec["categorical"]:
        # Linear models leave out FCK, so the other coefficients are offsets from it.
        drop = [cfg.REFERENCE_CATEGORY] if name in LINEAR_MODELS else None
        steps.append(
            ("cat", OneHotEncoder(drop=drop, sparse_output=False), spec["categorical"])
        )
    return Pipeline(
        [
            ("preprocess", ColumnTransformer(steps, verbose_feature_names_out=False)),
            ("regressor", _regressor(name, cfg.MODEL_SETTINGS[settings][name])),
        ]
    )


def feature_names(model):
    names = model.named_steps["preprocess"].get_feature_names_out()
    return [n.replace(f"{cfg.CATEGORY}_", "") for n in names]
