"""Shared helpers for the LightGBM model: data loading, game-level splits, category handling, feature lists."""
import os
import duckdb
import numpy as np
import pandas as pd
from train_baseline import NUM_A, CAT_A, NUM_B, CAT_B, SETS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATS = {"speed": ["blitz", "rapid"], "phase": ["opening", "middlegame", "endgame"]}
RAW_FLOAT = sorted(set(NUM_B) - {"log_clock_start", "in_check", "move_number", "n_legal_moves", "n_captures_available",
                                 "king_exposure"})
MOVES = os.path.join(ROOT, "data", "processed", "moves.parquet")


def split_threshold(moves=MOVES, test_frac=0.2):
    """Same rule as train_baseline: latest 20% of games (by start time) are the test set."""
    con = duckdb.connect()
    return con.execute(f"""select quantile_cont(epoch(utc_datetime), {1 - test_frac}) from
        (select game_id, any_value(utc_datetime) utc_datetime from read_parquet('{moves}') group by 1)""").fetchone()[0]


def load_moves(where, moves=MOVES, extra=(), limit_rows=None):
    """Features + target + integer game key `g` + game start epoch `t`, as float32 (RAM-friendly)."""
    cols = sorted(set(NUM_B + CAT_B) - {"log_clock_start"})
    sel = []
    for c in cols + list(extra):
        if c in CATS: sel.append(c)
        elif c in ("in_check",): sel.append(f"{c}::TINYINT as {c}")
        elif c in ("move_number", "n_legal_moves", "n_captures_available", "king_exposure"): sel.append(f"{c}::SMALLINT as {c}")
        else: sel.append(f"{c}::FLOAT as {c}")
    sel += ["target_blunder::TINYINT as target_blunder", "(hash(game_id) % 9223372036854775807)::BIGINT as g",
            "epoch(utc_datetime)::DOUBLE as t"]
    sample = f"using sample {limit_rows} rows (reservoir, 42)" if limit_rows else ""
    con = duckdb.connect(); con.execute("set threads=2; set memory_limit='1200MB'")
    df = con.execute(f"select {', '.join(sel)} from read_parquet('{moves}') where {where} {sample}").df()
    return prepare(df)


def prepare(df):
    """Derived columns used by every model (identical to train_baseline.load)."""
    df = df.copy()
    df["clock_ratio"] = df["clock_ratio"].fillna(1.0).astype("float32")
    df["in_check"] = df["in_check"].astype("int8")
    df["log_clock_start"] = np.log1p(df["clock_start"]).astype("float32")
    for c, cats in CATS.items():
        df[c] = pd.Categorical(df[c].astype(str), categories=cats)
    return df


def split_games_tail(g, t, frac=0.15, es_share=0.5):
    """Split games by start time: the last `frac` of GAMES are the validation period, itself cut by game into an
    earlier half (early stopping/tuning) and a later half (calibration). Returns three disjoint boolean masks
    (fit, val_es, val_cal) over the rows. A game is never split across slices."""
    g = np.asarray(g); t = np.asarray(t)
    games = pd.DataFrame({"g": g, "t": t}).groupby("g", sort=False)["t"].min().reset_index().sort_values(["t", "g"])
    n = len(games)
    n_val = int(round(n * frac)); n_es = int(round(n_val * es_share))
    ids = games["g"].values
    fit_ids, es_ids, cal_ids = ids[: n - n_val], ids[n - n_val: n - n_val + n_es], ids[n - n_val + n_es:]
    return np.isin(g, fit_ids), np.isin(g, es_ids), np.isin(g, cal_ids)


def feature_list(name):
    num, cat = SETS[name]
    return num + cat


def to_lgb_frame(df, feats):
    """Frame with fixed categorical dtypes so train, test and app scoring agree on category codes."""
    X = df[feats].copy()
    for c, cats in CATS.items():
        if c in X: X[c] = pd.Categorical(X[c].astype(str), categories=cats)
    return X
