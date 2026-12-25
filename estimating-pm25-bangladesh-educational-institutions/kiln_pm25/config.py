"""Paths, feature sets and model settings used across the project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "institutions_features.csv"
KILN_PATH = ROOT / "data" / "kiln_centroids.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

SEED = 42
N_FOLDS = 5

TARGET = "pm25_ug_m3"
POLLUTANTS = ["NO2", "SO2", "CO", "O3", "CH4", "HCHO", "NH3", "AOD"]
DISTANCE = "distance_km"
CATEGORY = "kiln_category"
REFERENCE_CATEGORY = "FCK"

# FS-1: pollutants only. FS-2: FS-1 plus kiln distance and kiln category.
FEATURE_SETS = {
    "FS-1": {"numeric": POLLUTANTS, "categorical": []},
    "FS-2": {"numeric": [DISTANCE] + POLLUTANTS, "categorical": [CATEGORY]},
}

MODEL_NAMES = {
    "linear": "Linear Regression",
    "lasso": "Lasso Regression",
    "svr": "SVR",
    "mlp": "MLP",
    "rf": "Random Forest",
    "gb": "Gradient Boosting",
}

# "paper": the settings listed in the model configuration table of the paper.
# "tuned": settings from a hyperparameter search that was run on FS-2 only.
# Each setting is applied unchanged to both feature sets.
MODEL_SETTINGS = {
    "paper": {
        "linear": {},
        "lasso": {"alpha": 0.1},
        "svr": {"C": 1.0},
        "mlp": {"hidden_layer_sizes": (50, 50)},
        "rf": {"n_estimators": 300},
        "gb": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3},
    },
    "tuned": {
        "linear": {},
        "lasso": {"alpha": 0.00017633677755631973},
        "svr": {"C": 4.372238243123156, "epsilon": 0.543011603664663},
        "mlp": {
            "hidden_layer_sizes": (50, 50),
            "alpha": 0.0013786931786161302,
            "learning_rate_init": 0.0008713336523655369,
        },
        "rf": {"n_estimators": 1000, "max_features": 0.8},
        "gb": {
            "n_estimators": 475,
            "learning_rate": 0.08015000497368376,
            "max_depth": 5,
            "min_samples_split": 6,
        },
    },
}
