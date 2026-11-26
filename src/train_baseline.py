"""Baseline: logistic regression, temporal split by game (latest 20% of games = test).
(a) rating + clock + time control   (b) (a) + board features + eval_start. Nothing target_* is a feature."""
import argparse, json, os, time
import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUM_A = ["player_rating", "opponent_rating", "rating_diff", "clock_start", "log_clock_start", "opponent_clock",
         "clock_ratio", "clock_diff", "base_seconds", "increment"]
CAT_A = ["speed"]
NUM_B = NUM_A + ["move_number", "material_balance", "total_material", "n_legal_moves", "in_check",
                 "n_captures_available", "king_exposure", "eval_start", "win_chance_start"]
CAT_B = ["speed", "phase"]
SETS = {"a_rating_clock_timecontrol": (NUM_A, CAT_A), "b_plus_board_eval": (NUM_B, CAT_B)}
assert not any(c.startswith("target_") for c in NUM_B + CAT_B)


def load(path, where, limit_rows=None):
    cols = sorted(set(NUM_B + CAT_B) - {"log_clock_start"}) + ["target_blunder", "game_id"]
    cs = ", ".join(cols)
    sample = f"using sample {limit_rows} rows (reservoir, 42)" if limit_rows else ""
    q = f"select {cs} from read_parquet('{path}') where {where} {sample}"
    con = duckdb.connect(); con.execute("set threads=2; set memory_limit='1500MB'")
    df = con.execute(q).df()
    for c in df.columns:
        if df[c].dtype == "float64": df[c] = df[c].astype("float32")
    df["clock_ratio"] = df["clock_ratio"].fillna(1.0)   # null only for increment-only controls (base 0)
    df["in_check"] = df["in_check"].astype("int8")
    df["log_clock_start"] = np.log1p(df["clock_start"]).astype("float32")
    return df


def calib(y, p, speed, bins=10):
    rows = []
    for s in sorted(set(speed)):
        m = speed == s
        d = pd.DataFrame({"y": y[m], "p": p[m]})
        d["bin"] = pd.qcut(d["p"], bins, duplicates="drop")
        g = d.groupby("bin", observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"), observed_rate=("y", "mean"))
        for _, r in g.iterrows():
            rows.append({"speed": s, "n": int(r.n), "mean_pred": round(float(r.mean_pred), 4), "observed_rate": round(float(r.observed_rate), 4)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", default=os.path.join(ROOT, "data", "processed", "moves.parquet"))
    ap.add_argument("--train-rows", type=int, default=3_000_000, help="random subsample of train moves (RAM)")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--out-metrics", default=os.path.join(ROOT, "reports", "baseline_metrics.json"))
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    a = ap.parse_args()
    con = duckdb.connect()
    thr = con.execute(f"""select quantile_cont(epoch(utc_datetime), {1 - a.test_frac}) from
        (select game_id, any_value(utc_datetime) utc_datetime from read_parquet('{a.moves}') group by 1)""").fetchone()[0]
    tr_w, te_w = f"epoch(utc_datetime) < {thr}", f"epoch(utc_datetime) >= {thr}"
    t0 = time.time()
    train = load(a.moves, tr_w, a.train_rows)
    test = load(a.moves, te_w)
    assert set(train.game_id) .isdisjoint(set(test.game_id)), "game leakage between train and test"
    metrics = {"split_threshold_utc_epoch": float(thr), "split_threshold_utc": str(pd.to_datetime(thr, unit="s")),
               "train_moves_used": int(len(train)), "test_moves": int(len(test)),
               "train_games": int(train.game_id.nunique()), "test_games": int(test.game_id.nunique()),
               "train_blunder_rate": float(train.target_blunder.mean()), "test_blunder_rate": float(test.target_blunder.mean()),
               "models": {}}
    os.makedirs(a.models, exist_ok=True)
    for name, (num, cat) in SETS.items():
        pre = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        pipe = Pipeline([("pre", pre), ("lr", LogisticRegression(class_weight="balanced", max_iter=300))])
        pipe.fit(train[num + cat], train.target_blunder)
        p = pipe.predict_proba(test[num + cat])[:, 1]
        y = test.target_blunder.values
        per = {s: {"n": int((test.speed == s).sum()),
                   "average_precision": float(average_precision_score(y[(test.speed == s).values], p[(test.speed == s).values])),
                   "roc_auc": float(roc_auc_score(y[(test.speed == s).values], p[(test.speed == s).values]))}
               for s in sorted(test.speed.unique())}
        metrics["models"][name] = {
            "features": num + cat, "average_precision": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "by_speed": per,
            "calibration_by_speed_decile": calib(y, p, test.speed.values),
            "note": "class_weight=balanced -> probabilities are inflated vs the true base rate; compare ranking (AP/AUC) and the shape of the calibration."}
        joblib.dump(pipe, os.path.join(a.models, f"baseline_{name}.joblib"), compress=3)
        print(name, "AP", round(metrics["models"][name]["average_precision"], 4), "AUC", round(metrics["models"][name]["roc_auc"], 4), flush=True)
    metrics["seconds"] = round(time.time() - t0)
    os.makedirs(os.path.dirname(a.out_metrics), exist_ok=True)
    json.dump(metrics, open(a.out_metrics, "w"), indent=1)


if __name__ == "__main__":
    main()
