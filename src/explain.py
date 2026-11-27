"""SHAP (TreeExplainer) for LightGBM model (b) on a 20k-move random test sample. Values are in LOG-ODDS of the
UNCALIBRATED booster (the isotonic calibrator is a monotone map on top of it and is not explained)."""
import os, sys
import lightgbm as lgb, numpy as np, pandas as pd, shap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgbm_common import *

BG, GREEN, RED, TXT, GRID, BLUE = "#312E2B", "#81B64C", "#FA412D", "#EDEDED", "#4a4642", "#5C9BD6"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.edgecolor": GRID,
    "axes.labelcolor": TXT, "text.color": TXT, "xtick.color": TXT, "ytick.color": TXT, "axes.grid": False,
    "grid.color": GRID, "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False})
FIG = os.path.join(ROOT, "reports", "figures")
NAME = "b_plus_board_eval"


def main(n=20_000, seed=42):
    feats = feature_list(NAME)
    thr = split_threshold()
    test = load_moves(f"epoch(utc_datetime) >= {thr}", limit_rows=n)   # seeded reservoir sample of test moves
    booster = lgb.Booster(model_file=os.path.join(ROOT, "models", "lgbm_b.txt"))
    X = to_lgb_frame(test, feats)
    ex = shap.TreeExplainer(booster)
    sv = ex.shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    raw = booster.predict(X, raw_score=True)
    base = float(np.ravel(ex.expected_value)[-1])
    err = float(np.abs(base + sv.sum(1) - raw).max())
    print("max |base + sum(shap) - raw|:", err)
    assert err < 1e-4
    num = X.copy()
    for c in CATS: num[c] = num[c].cat.codes
    out = pd.concat([X.reset_index(drop=True), pd.DataFrame(sv, columns=[f"shap_{f}" for f in feats])], axis=1)
    out["base_value"] = base; out["raw_score"] = raw; out["target_blunder"] = test.target_blunder.values
    out.to_parquet(os.path.join(ROOT, "reports", "shap_sample.parquet"), index=False)
    expl = shap.Explanation(values=sv, base_values=np.full(len(sv), base), data=num.values, feature_names=feats)
    # beeswarm
    plt.figure(figsize=(10, 7)); shap.plots.beeswarm(expl, max_display=len(feats), show=False, color=plt.get_cmap("coolwarm"))
    for lab in plt.gca().get_yticklabels() + plt.gca().get_xticklabels(): lab.set_color(TXT)   # shap hard-codes dark label colour
    plt.title("SHAP beeswarm, model (b), log-odds, 20k test moves"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "shap_beeswarm.png"), dpi=150); plt.close()
    # bar importance
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7)); ax.barh(imp.index, imp.values, color=GREEN)
    ax.set_xlabel("mean |SHAP| (log-odds)"); ax.set_title("Feature importance (SHAP), model (b)"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "shap_importance.png"), dpi=150); plt.close(fig)
    # dependence plots
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, f in zip(axes.ravel(), ["clock_start", "player_rating", "eval_start", "n_legal_moves"]):
        x, y = X[f].values.astype(float), sv[:, feats.index(f)]
        ax.scatter(x, y, s=4, alpha=.25, color=BLUE, rasterized=True)
        bins = np.unique(np.quantile(x, np.linspace(0, 1, 26)))
        idx = np.clip(np.digitize(x, bins[1:-1]), 0, len(bins) - 2)
        m = pd.DataFrame({"i": idx, "x": x, "y": y}).groupby("i").mean()
        ax.plot(m.x, m.y, color=GREEN, lw=2.5, label="binned mean"); ax.axhline(0, color=GRID, lw=1)
        if f == "clock_start": ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel(f + (" (s)" if f == "clock_start" else "")); ax.set_ylabel("SHAP (log-odds)"); ax.set_title(f)
        ax.grid(True, color=GRID, alpha=.5)
    axes[0, 0].legend(); fig.suptitle("SHAP dependence, model (b)", fontweight="bold"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "shap_dependence.png"), dpi=150); plt.close(fig)
    print(imp.sort_values(ascending=False).round(4).to_string())


if __name__ == "__main__":
    main()
