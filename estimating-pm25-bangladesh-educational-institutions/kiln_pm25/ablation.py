"""Five-fold cross-validation of six models on FS-1 and FS-2.

    python -m kiln_pm25.ablation                    # settings listed in the paper
    python -m kiln_pm25.ablation --settings tuned   # tuned settings, both feature sets
"""

import argparse

import pandas as pd
from sklearn.model_selection import cross_validate

from . import config as cfg
from .modeling import get_xy, load_data, make_folds, make_model

SCORING = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}


def evaluate(df, name, feature_set, settings):
    """One row per fold, so any summary can be recomputed from the output."""
    X, y = get_xy(df, feature_set)
    cv = cross_validate(
        make_model(name, feature_set, settings), X, y, cv=make_folds(), scoring=SCORING
    )
    return pd.DataFrame(
        {
            "settings": settings,
            "feature_set": feature_set,
            "model": name,
            "fold": range(1, cfg.N_FOLDS + 1),
            "r2": cv["test_r2"],
            "rmse": -cv["test_rmse"],
            "fit_seconds": cv["fit_time"],
        }
    )


def summarize(folds):
    """Mean and population SD over the folds (numpy's default, ddof=0)."""
    grouped = folds.groupby(["settings", "feature_set", "model"], sort=False)
    return grouped.agg(
        r2_mean=("r2", "mean"),
        r2_std=("r2", lambda s: s.std(ddof=0)),
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", lambda s: s.std(ddof=0)),
        fit_seconds_mean=("fit_seconds", "mean"),
    ).reset_index()


def compare(folds):
    """Gain from the kiln variables, paired by fold (FS-2 minus FS-1)."""
    rows = []
    for name, part in folds.groupby("model", sort=False):
        wide = part.pivot(index="fold", columns="feature_set", values=["r2", "rmse"])
        d_r2 = wide["r2"]["FS-2"] - wide["r2"]["FS-1"]
        d_rmse = wide["rmse"]["FS-1"] - wide["rmse"]["FS-2"]
        rows.append(
            {
                "model": name,
                "r2_fs1": wide["r2"]["FS-1"].mean(),
                "r2_fs2": wide["r2"]["FS-2"].mean(),
                "r2_gain": d_r2.mean(),
                "rmse_fs1": wide["rmse"]["FS-1"].mean(),
                "rmse_fs2": wide["rmse"]["FS-2"].mean(),
                "rmse_drop": d_rmse.mean(),
                "folds_improved": int((d_rmse > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", choices=list(cfg.MODEL_SETTINGS), default="paper")
    parser.add_argument("--models", nargs="+", choices=list(cfg.MODEL_NAMES),
                        default=list(cfg.MODEL_NAMES))
    args = parser.parse_args()

    df = load_data()
    parts = []
    for name in args.models:
        for feature_set in cfg.FEATURE_SETS:
            part = evaluate(df, name, feature_set, args.settings)
            print(f"{cfg.MODEL_NAMES[name]:<18} {feature_set}  "
                  f"R2 {part.r2.mean():.4f}  RMSE {part.rmse.mean():.4f}", flush=True)
            parts.append(part)
    folds = pd.concat(parts, ignore_index=True)

    cfg.RESULTS_DIR.mkdir(exist_ok=True)
    outputs = {"folds": folds, "summary": summarize(folds), "gain": compare(folds)}
    for label, table in outputs.items():
        table.to_csv(cfg.RESULTS_DIR / f"{args.settings}_{label}.csv",
                     index=False, float_format="%.6f")
    print("\n" + outputs["gain"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
