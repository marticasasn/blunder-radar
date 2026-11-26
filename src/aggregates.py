"""Aggregated blunder-rate tables (count, blunders, rate, Wilson 95% CI) over moves.parquet using DuckDB."""
import duckdb
import numpy as np
import pandas as pd

CLOCK_ORDER = ["<10s", "10-30s", "30-60s", "1-2min", "2-5min", ">5min"]
CLOCK_SQL = """case when clock_start < 10 then '<10s' when clock_start < 30 then '10-30s'
  when clock_start < 60 then '30-60s' when clock_start < 120 then '1-2min'
  when clock_start < 300 then '2-5min' else '>5min' end"""
RATING_SQL = """case when player_rating < 600 then '<600' when player_rating >= 2800 then '2800+'
  else printf('%d-%d', (player_rating // 200) * 200, (player_rating // 200) * 200 + 199) end"""
PHASE_ORDER = ["opening", "middlegame", "endgame"]


def wilson(k, n, z=1.96):
    k = np.asarray(k, float); n = np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    den = 1 + z * z / np.maximum(n, 1)
    centre = (p + z * z / (2 * np.maximum(n, 1))) / den
    half = z * np.sqrt(p * (1 - p) / np.maximum(n, 1) + z * z / (4 * np.maximum(n, 1) ** 2)) / den
    return centre - half, centre + half


def _finish(df):
    df["rate"] = df["blunders"] / df["count"]
    df["ci_low"], df["ci_high"] = wilson(df["blunders"], df["count"])
    return df


def breakdown(path, by):
    """by: list of (name, sql_expr). Returns count, blunders, rate, ci_low, ci_high per group."""
    sel = ", ".join(f"{e} as {n}" for n, e in by)
    grp = ", ".join(str(i + 1) for i in range(len(by)))
    q = f"select {sel}, count(*) as count, sum(target_blunder)::bigint as blunders from read_parquet('{path}') group by {grp}"
    con = duckdb.connect(); con.execute("set threads=2; set memory_limit='1GB'")
    df = con.execute(q).df()
    return _finish(df)


def sort_by(df, col, order):
    df[col] = pd.Categorical(df[col], categories=order, ordered=True)
    return df


def all_breakdowns(path):
    out = {}
    d = breakdown(path, [("clock_bucket", CLOCK_SQL)]); out["by_clock_bucket"] = sort_by(d, "clock_bucket", CLOCK_ORDER).sort_values("clock_bucket")
    d = breakdown(path, [("rating_band", RATING_SQL), ("band_start", "least(greatest((player_rating // 200) * 200, 400), 2800)")])
    out["by_rating_band"] = d.sort_values("band_start").drop(columns="band_start").reset_index(drop=True)
    d = breakdown(path, [("phase", "phase")]); out["by_phase"] = sort_by(d, "phase", PHASE_ORDER).sort_values("phase")
    out["by_speed"] = breakdown(path, [("speed", "speed")]).sort_values("speed")
    d = breakdown(path, [("clock_bucket", CLOCK_SQL), ("speed", "speed")])
    out["by_clock_bucket_speed"] = sort_by(d, "clock_bucket", CLOCK_ORDER).sort_values(["speed", "clock_bucket"])
    return {k: v.reset_index(drop=True) for k, v in out.items()}


def drop_histogram(path, bin_width=0.02):
    q = f"""select floor(target_drop / {bin_width}) * {bin_width} as bin_start, count(*) as count
            from read_parquet('{path}') group by 1 order by 1"""
    return duckdb.connect().execute(q).df()
