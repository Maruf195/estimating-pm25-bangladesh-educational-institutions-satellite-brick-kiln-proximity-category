"""Draw the result figures.

    python -m kiln_pm25.figures [--settings paper|tuned]

Run kiln_pm25.ablation with the same settings first.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict

from . import config as cfg
from .modeling import feature_names, get_xy, load_data, make_folds, make_model

BLUE, ORANGE, GREY = "#2a6fbb", "#d9742b", "#8a8a8a"
UNIT = "µg/m³"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, stem, settings):
    cfg.FIGURES_DIR.mkdir(exist_ok=True)
    path = cfg.FIGURES_DIR / f"{stem}_{settings}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path.relative_to(cfg.ROOT)}")


def plot_comparison(summary, metric, label, settings):
    """Mean over folds for both feature sets; error bars are one SD."""
    models = list(summary.model.unique())
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for shift, fs, color in ((-0.2, "FS-1", BLUE), (0.2, "FS-2", ORANGE)):
        part = summary[summary.feature_set == fs].set_index("model").loc[models]
        mean, std = part[f"{metric}_mean"], part[f"{metric}_std"]
        ax.bar(x + shift, mean, 0.38, yerr=std, color=color, label=fs, capsize=2,
               error_kw={"lw": 0.8})
        for xi, m, s in zip(x + shift, mean, std):
            ax.annotate(f"{m:.3f}", (xi, m + s), xytext=(0, 3), fontsize=7.5,
                        textcoords="offset points", ha="center")
    ax.set_xticks(x, [cfg.MODEL_NAMES[m].replace(" ", "\n") for m in models])
    ax.set_ylabel(label)
    ax.margins(y=0.12)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    save(fig, f"{metric}_comparison", settings)


def plot_predictions(df, name, settings):
    """Every institution is predicted by the model that did not train on it."""
    X, y = get_xy(df, "FS-2")
    pred = cross_val_predict(make_model(name, "FS-2", settings), X, y, cv=make_folds())
    lim = [min(y.min(), pred.min()) - 3, max(y.max(), pred.max()) + 3]
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter(y, pred, s=5, alpha=0.25, color=BLUE, linewidths=0, rasterized=True)
    ax.plot(lim, lim, "--", color="black", lw=1)
    ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel=f"GHAP PM$_{{2.5}}$ ({UNIT})",
           ylabel=f"Predicted PM$_{{2.5}}$ ({UNIT})")
    save(fig, f"{name}_predicted_vs_observed", settings)


def plot_attribution(df, name, settings, stem, xlabel):
    """Feature importances or coefficients of a model fitted to all rows."""
    X, y = get_xy(df, "FS-2")
    model = make_model(name, "FS-2", settings).fit(X, y)
    reg = model.named_steps["regressor"]
    values = getattr(reg, "feature_importances_", None)
    values = pd.Series(reg.coef_ if values is None else values, feature_names(model))
    values = values.reindex(values.abs().sort_values().index)
    values.sort_values(key=abs, ascending=False).rename("value").rename_axis(
        "feature").to_csv(cfg.RESULTS_DIR / f"{settings}_{stem}.csv", float_format="%.6f")

    colors = [BLUE if f in cfg.POLLUTANTS else GREY for f in values.index]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.barh(values.index.str.replace(cfg.DISTANCE, "Kiln distance"), values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(xlabel)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GREY)]
    ax.legend(handles, ["Atmospheric", "Kiln-derived"], frameon=False, ncol=2,
              loc="lower right", bbox_to_anchor=(1, 1))
    save(fig, stem, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", choices=list(cfg.MODEL_SETTINGS), default="paper")
    settings = parser.parse_args().settings

    summary = pd.read_csv(cfg.RESULTS_DIR / f"{settings}_summary.csv")
    plot_comparison(summary, "rmse", f"RMSE ({UNIT})", settings)
    plot_comparison(summary, "r2", "R²", settings)
    df = load_data()
    for name in ("rf", "gb"):
        plot_predictions(df, name, settings)
        plot_attribution(df, name, settings, f"{name}_importance",
                         "Mean decrease in impurity")
    plot_attribution(df, "linear", settings, "linear_coefficients",
                     f"Coefficient ({UNIT}); categories relative to FCK")


if __name__ == "__main__":
    main()
