"""Robustness to target saturation: repeat the main rates and the model AP on positions with
0.2 <= win_chance_start <= 0.8 (where a 20-point drop is possible both ways), and the clock effect inside each phase.
CIs: Wilson (treats moves as independent) and a game-level bootstrap (resamples whole games: moves of a game are correlated)."""
import json, os, sys
import duckdb, joblib, lightgbm as lgb, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregates import wilson, CLOCK_SQL, CLOCK_ORDER, PHASE_ORDER
from lgbm_common import *
from sklearn.metrics import average_precision_score, roc_auc_score

BG, GREEN, RED, TXT, GRID, BLUE = "#312E2B", "#81B64C", "#FA412D", "#EDEDED", "#4a4642", "#5C9BD6"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.edgecolor": GRID,
    "axes.labelcolor": TXT, "text.color": TXT, "xtick.color": TXT, "ytick.color": TXT, "axes.grid": True,
    "grid.color": GRID, "grid.alpha": .6, "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "legend.facecolor": BG, "legend.edgecolor": GRID})
FIG, TAB = os.path.join(ROOT, "reports", "figures"), os.path.join(ROOT, "tableau")
EVAL_SQL = """case when win_chance_start < 0.2 then '1 lost (<20%)' when win_chance_start < 0.4 then '2 worse (20-40%)'
  when win_chance_start <= 0.6 then '3 balanced (40-60%)' when win_chance_start <= 0.8 then '4 better (60-80%)' else '5 winning (>80%)' end"""
SUBSETS = {"all": "true", "balanced_0.2_0.8": "win_chance_start between 0.2 and 0.8"}
NBOOT = 500


def pct(ax): ax.yaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")


def rates():
    con = duckdb.connect(); con.execute("set threads=2; set memory_limit='1GB'")
    out = []
    for sname, cond in SUBSETS.items():
        for dim, expr in (("eval_side", EVAL_SQL), ("clock_bucket", CLOCK_SQL), ("phase", "phase")):
            d = con.execute(f"""select '{sname}' subset, '{dim}' dimension, {expr} as "group", count(*) count, sum(target_blunder)::bigint blunders
                from read_parquet('{MOVES}') where {cond} group by 3""").df()
            out.append(d)
    df = pd.concat(out, ignore_index=True)
    df["group"] = df["group"].str.replace(r"^\d ", "", regex=True)
    df["rate"] = df.blunders / df["count"]
    df["ci_low"], df["ci_high"] = wilson(df.blunders, df["count"])
    order = {"clock_bucket": CLOCK_ORDER, "phase": PHASE_ORDER}
    df["o"] = [order[d].index(g) if d in order else 0 for d, g in zip(df.dimension, df["group"])]
    df = df.sort_values(["subset", "dimension", "o", "group"]).drop(columns="o")
    df.round(6).to_csv(os.path.join(TAB, "robustness_rates.csv"), index=False)
    return df


def clock_phase():
    con = duckdb.connect(); con.execute("set threads=2; set memory_limit='1500MB'")
    per = {}
    rows = []
    for sname, cond in SUBSETS.items():
        g = con.execute(f"""select hash(game_id) g, {CLOCK_SQL} cb, phase, count(*) n, sum(target_blunder)::INT k
            from read_parquet('{MOVES}') where {cond} group by 1,2,3""").df()
        g["cell"] = g.cb.map({c: i for i, c in enumerate(CLOCK_ORDER)}) * 3 + g.phase.map({p: i for i, p in enumerate(PHASE_ORDER)})
        gi = pd.factorize(g.g)[0]; G = gi.max() + 1
        N = np.zeros((G, 18)); K = np.zeros((G, 18))
        np.add.at(N, (gi, g.cell.values), g.n.values); np.add.at(K, (gi, g.cell.values), g.k.values)
        rng = np.random.default_rng(42)
        bn, bk = [], []
        for _ in range(NBOOT):
            w = rng.multinomial(G, np.full(G, 1 / G)).astype(float)
            bn.append(w @ N); bk.append(w @ K)
        bn, bk = np.array(bn), np.array(bk)
        br = bk / np.maximum(bn, 1)
        n, k = N.sum(0), K.sum(0)
        lo, hi = wilson(k, n)
        for c in range(18):
            rows.append({"subset": sname, "clock_bucket": CLOCK_ORDER[c // 3], "phase": PHASE_ORDER[c % 3], "count": int(n[c]), "blunders": int(k[c]),
                         "rate": k[c] / n[c] if n[c] else np.nan, "wilson_low": lo[c], "wilson_high": hi[c],
                         "boot_game_low": np.nanpercentile(br[:, c], 2.5), "boot_game_high": np.nanpercentile(br[:, c], 97.5)})
        # clock effect within phase: (<30s) vs (>=2 min) rate ratio and difference, game bootstrap
        low_c, hi_c = [0, 1], [4, 5]
        for pi, ph in enumerate(PHASE_ORDER):
            lc = [c * 3 + pi for c in low_c]; hc = [c * 3 + pi for c in hi_c]
            def rr(Nm, Km):
                return (Km[..., lc].sum(-1) / Nm[..., lc].sum(-1)), (Km[..., hc].sum(-1) / Nm[..., hc].sum(-1))
            a, b = rr(N.sum(0), K.sum(0)); ba, bb = rr(bn, bk)
            ratio, diff = a / b, a - b
            per[(sname, ph)] = {"subset": sname, "phase": ph, "rate_under_30s": a, "rate_over_2min": b,
                "n_under_30s": int(N[:, lc].sum()), "n_over_2min": int(N[:, hc].sum()),
                "rate_ratio": ratio, "ratio_boot_low": np.nanpercentile(ba / bb, 2.5), "ratio_boot_high": np.nanpercentile(ba / bb, 97.5),
                "diff_points": diff * 100, "diff_boot_low": np.nanpercentile((ba - bb) * 100, 2.5), "diff_boot_high": np.nanpercentile((ba - bb) * 100, 97.5)}
    cp = pd.DataFrame(rows)
    cp.round(6).to_csv(os.path.join(TAB, "clock_by_phase.csv"), index=False)
    eff = pd.DataFrame(per.values())
    eff.round(6).to_csv(os.path.join(TAB, "clock_effect_by_phase.csv"), index=False)
    return cp, eff


EVAL_ORDER = ["lost (<20%)", "worse (20-40%)", "balanced (40-60%)", "better (60-80%)", "winning (>80%)"]
PANEL_ORDER = {"clock_bucket": CLOCK_ORDER, "phase": PHASE_ORDER, "eval_side": EVAL_ORDER}


def rates_fig(rt):
    """fig 1: rates all vs balanced. Each panel uses one fixed category order and both subsets are placed on it;
    a category a subset does not have (balanced subset: lost / winning) is left empty with an "n/a" label."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, dim in zip(axes, ("clock_bucket", "phase", "eval_side")):
        order = PANEL_ORDER[dim]
        ymax = rt[rt.dimension == dim].ci_high.max()
        for j, (sname, col) in enumerate((("all", GREEN), ("balanced_0.2_0.8", BLUE))):
            d = rt[(rt.dimension == dim) & (rt.subset == sname)].set_index("group").reindex(order)
            x = np.arange(len(order)) + (j - .5) * .38
            ax.bar(x, d.rate.fillna(0), .36, color=col, label=sname.replace("_", " "),
                   yerr=[(d.rate - d.ci_low).fillna(0), (d.ci_high - d.rate).fillna(0)], ecolor=TXT, capsize=2)
            for xi, r in zip(x, d.rate):
                if np.isnan(r):
                    ax.text(xi, ymax * .02, "n/a", ha="center", va="bottom", fontsize=9, color=TXT, alpha=.7)
            if dim == "eval_side" and sname == "all":
                i = order.index("lost (<20%)")
                ax.annotate("0%: can't drop 20 pts", (x[i], ymax * .01), xytext=(x[i] - .12, ymax * .2), ha="left",
                            fontsize=9, color=TXT, bbox=dict(boxstyle="round,pad=.25", fc=BG, ec=GRID),
                            arrowprops=dict(arrowstyle="-", color=TXT, lw=.8))
        ax.set_xticks(np.arange(len(order))); ax.set_xticklabels([s.split(" (")[0] for s in order], rotation=20)
        pct(ax); ax.set_title(dim.replace("_", " ")); ax.set_ylabel("Blunder rate")
    axes[0].legend(); fig.suptitle("Blunder rates: all positions vs balanced positions (win chance 20-80%)", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "robustness_rates.png"), dpi=150); plt.close(fig)


def figs(rt, cp):
    rates_fig(rt)
    # fig 2: clock x phase
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, sname in zip(axes, SUBSETS):
        for ph, col in zip(PHASE_ORDER, (BLUE, RED, GREEN)):
            d = cp[(cp.subset == sname) & (cp.phase == ph) & (cp["count"] >= 2000)]
            x = [CLOCK_ORDER.index(c) for c in d.clock_bucket]
            ax.plot(x, d.rate, "-o", color=col, label=ph)
            ax.fill_between(x, d.boot_game_low, d.boot_game_high, color=col, alpha=.25)
        ax.set_xticks(range(6)); ax.set_xticklabels(CLOCK_ORDER); pct(ax); ax.set_xlabel("Clock at start of turn")
        ax.set_title(sname.replace("_", " ")); 
    axes[0].set_ylabel("Blunder rate"); axes[0].legend(title="phase (band = 95% game bootstrap)")
    fig.suptitle("Clock effect within each phase", fontweight="bold"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "clock_by_phase.png"), dpi=150); plt.close(fig)


def model_ap():
    thr = split_threshold()
    test = load_moves(f"epoch(utc_datetime) >= {thr}")
    y = test.target_blunder.values
    bal = ((test.win_chance_start >= 0.2) & (test.win_chance_start <= 0.8)).values
    out = {"test_moves": int(len(test)), "balanced_moves": int(bal.sum()), "base_rate_all": float(y.mean()), "base_rate_balanced": float(y[bal].mean()), "models": {}}
    for name in SETS:
        feats = feature_list(name)
        base = joblib.load(os.path.join(ROOT, "models", f"baseline_{name}.joblib")).predict_proba(test[feats])[:, 1]
        b = lgb.Booster(model_file=os.path.join(ROOT, "models", f"lgbm_{name[0]}.txt"))
        lg = b.predict(to_lgb_frame(test, feats))
        r = {}
        for mname, p in (("baseline_logistic", base), ("lightgbm", lg)):
            r[mname] = {"all": {"average_precision": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p))},
                        "balanced_0.2_0.8": {"average_precision": float(average_precision_score(y[bal], p[bal])), "roc_auc": float(roc_auc_score(y[bal], p[bal]))}}
            for ph in PHASE_ORDER:
                m = bal & (test.phase == ph).values
                r[mname][f"balanced_{ph}"] = {"n": int(m.sum()), "average_precision": float(average_precision_score(y[m], p[m])), "roc_auc": float(roc_auc_score(y[m], p[m]))}
        out["models"][name] = r
    json.dump(out, open(os.path.join(ROOT, "reports", "robustness_model.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    rt = rates(); cp, eff = clock_phase(); figs(rt, cp)
    print(rt.to_string()); print(cp.to_string()); print(eff.to_string())
    if "--no-model" not in sys.argv:
        print(json.dumps(model_ap(), indent=1))
