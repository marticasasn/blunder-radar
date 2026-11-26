"""Builds notebooks/01_eda.ipynb (run it afterwards with nbconvert --execute --inplace)."""
import nbformat as nbf, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook()
C = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip("\n")))
M = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

M("# Blunder Radar - exploratory analysis\nBlunder = the mover's win chance drops by >= 0.20 after the move (Lichess formula, eval capped at +-10 pawns). "
  "All rates come with 95% Wilson confidence intervals. Features are start-of-turn only; `target_*` columns are labels.")
C("""
import os, sys, json
import numpy as np, pandas as pd, duckdb
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.abspath("..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from aggregates import all_breakdowns, drop_histogram
MOVES = os.path.join(ROOT, "data", "processed", "moves.parquet")
FIG = os.path.join(ROOT, "reports", "figures"); os.makedirs(FIG, exist_ok=True)
BG, GREEN, RED, TXT, GRID = "#312E2B", "#81B64C", "#FA412D", "#EDEDED", "#4a4642"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.edgecolor": GRID,
    "axes.labelcolor": TXT, "text.color": TXT, "xtick.color": TXT, "ytick.color": TXT, "axes.grid": True,
    "grid.color": GRID, "grid.alpha": .6, "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "legend.facecolor": BG, "legend.edgecolor": GRID})
def save(fig, name): fig.tight_layout(); fig.savefig(os.path.join(FIG, name + ".png"), dpi=150); plt.show()
def pct(ax): ax.yaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
tabs = all_breakdowns(MOVES)
tot = duckdb.connect().execute(f"select count(*), count(distinct game_id), avg(target_blunder) from '{MOVES}'").fetchone()
print(f"{tot[0]:,} moves, {tot[1]:,} games, overall blunder rate {tot[2]*100:.2f}%")
""")
M("## Blunder rate by clock at start of turn")
C("""
def bar_rate(df, x, name, title, xlabel, color=GREEN, rot=0):
    fig, ax = plt.subplots(figsize=(9, 5))
    r = df["rate"].values
    ax.bar(df[x].astype(str), r, color=color, width=.65, yerr=[r - df.ci_low, df.ci_high - r], ecolor=TXT, capsize=4)
    for i, (rr, n) in enumerate(zip(r, df["count"])):
        ax.text(i, df.ci_high.iloc[i] + .002, f"{rr*100:.1f}%\\nn={n/1e6:.2f}M" if n > 1e6 else f"{rr*100:.1f}%\\nn={n/1e3:.0f}k", ha="center", fontsize=9)
    pct(ax); ax.set_ylabel("Blunder rate"); ax.set_xlabel(xlabel); ax.set_title(title); plt.setp(ax.get_xticklabels(), rotation=rot)
    ax.set_ylim(0, df.ci_high.max() * 1.25); save(fig, name)
bar_rate(tabs["by_clock_bucket"], "clock_bucket", "blunder_by_clock", "Blunder rate by time left on the clock", "Clock at start of turn", RED)
tabs["by_clock_bucket"]
""")
M("## By rating band (200-point bands)")
C("""
bar_rate(tabs["by_rating_band"], "rating_band", "blunder_by_rating", "Blunder rate by player rating", "Player rating (Glicko-2)", GREEN, rot=45)
tabs["by_rating_band"]
""")
M("## By game phase")
C("""
bar_rate(tabs["by_phase"], "phase", "blunder_by_phase", "Blunder rate by game phase", "Phase (material rule)")
tabs["by_phase"]
""")
M("## Blitz vs rapid")
C("""
bar_rate(tabs["by_speed"], "speed", "blunder_by_speed", "Blunder rate by speed", "Speed")
tabs["by_speed"]
""")
M("## Clock bucket x speed")
C("""
d = tabs["by_clock_bucket_speed"]; fig, ax = plt.subplots(figsize=(9, 5))
for s, col in zip(["blitz", "rapid"], [RED, GREEN]):
    g = d[d.speed == s].sort_values("clock_bucket"); x = np.arange(len(g)); r = g.rate.values
    ax.errorbar(x, r, yerr=[r - g.ci_low, g.ci_high - r], color=col, marker="o", lw=2.5, capsize=4, label=s)
ax.set_xticks(range(6)); ax.set_xticklabels(["<10s", "10-30s", "30-60s", "1-2min", "2-5min", ">5min"])
pct(ax); ax.set_ylabel("Blunder rate"); ax.set_xlabel("Clock at start of turn"); ax.set_title("Time pressure hurts, in both speeds"); ax.legend()
save(fig, "blunder_by_clock_speed"); d
""")
M("## Eval and clock coverage by speed (before filtering, scanned games)")
C("""
cov = pd.DataFrame(json.load(open("/mnt/HC_Volume_107397143/blunder-radar/processed/scan_stats.json"))["coverage_by_speed"]).T
cov = cov.loc[["ultrabullet", "bullet", "blitz", "rapid", "classical"]]
fig, ax = plt.subplots(figsize=(9, 5)); x = np.arange(len(cov)); w = .38
ax.bar(x - w/2, cov.eval_pct, w, color=GREEN, label="has [%eval]"); ax.bar(x + w/2, cov.clk_pct, w, color=RED, label="has [%clk]")
for i, (e, c) in enumerate(zip(cov.eval_pct, cov.clk_pct)):
    ax.text(i - w/2, e + 1, f"{e:.0f}%", ha="center", fontsize=9); ax.text(i + w/2, c + 1, f"{c:.0f}%", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(cov.index); ax.set_ylabel("% of rated games"); ax.set_ylim(0, 112)
ax.set_title("Only a minority of games carry engine evals"); ax.legend(); save(fig, "coverage_by_speed"); cov
""")
M("## Distribution of the win-chance drop (target_drop)")
C("""
h = drop_histogram(MOVES, 0.02); h = h[(h.bin_start > -0.6) & (h.bin_start < 1)]
fig, ax = plt.subplots(figsize=(9, 5)); cols = np.where(h.bin_start >= 0.2 - 1e-9, RED, GREEN)
ax.bar(h.bin_start + .01, h["count"], width=.018, color=cols); ax.set_yscale("log")
ax.axvline(0.2, color=TXT, ls="--", lw=1); ax.text(0.21, h["count"].max() / 3, "blunder: drop >= 0.20", color=RED)
ax.set_xlabel("Win-chance drop caused by the move (mover's view)"); ax.set_ylabel("Moves (log scale)")
ax.set_title("Most moves lose almost nothing; blunders are the long tail"); save(fig, "target_drop_distribution")
print(duckdb.connect().execute(f"select quantile_cont(target_drop, [.5,.9,.99,.999]) from '{MOVES}'").fetchone())
""")
nbf.write(nb, os.path.join(ROOT, "notebooks", "01_eda.ipynb"))
