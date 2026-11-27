"""Precompute risk + SHAP contributions for every move of sample_games.parquet and write models/model_card.json.
Contributions come from LightGBM pred_contrib (exact TreeSHAP, log-odds): base + sum(contributions) = raw score."""
import json, os, sys, platform
import joblib, lightgbm as lgb, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgbm_common import *

NAME = "b_plus_board_eval"
DROP = ["uci_moves", "movetext"]   # heavy per-game text, repeated per move; join back on game_id if needed


def score(df, booster, iso):
    feats = feature_list(NAME)
    d = prepare(df)
    X = to_lgb_frame(d, feats)
    contrib = booster.predict(X, pred_contrib=True)          # (n, F+1), last column = base value
    raw = booster.predict(X, raw_score=True)
    out = df.drop(columns=[c for c in DROP if c in df]).reset_index(drop=True)
    for i, f in enumerate(feats): out[f"shap_{f}"] = contrib[:, i].astype("float32")
    out["shap_base"] = contrib[:, -1].astype("float32")
    out["raw_score"] = raw.astype("float32")
    out["risk_uncalibrated"] = (1 / (1 + np.exp(-raw))).astype("float32")
    out["risk"] = iso.predict(1 / (1 + np.exp(-raw))).astype("float32")
    err = float(np.abs(contrib.sum(1) - raw).max())
    return out, err


def main():
    mdir = os.path.join(ROOT, "models")
    booster = lgb.Booster(model_file=os.path.join(mdir, "lgbm_b.txt"))
    iso = joblib.load(os.path.join(mdir, "calibrator_b.joblib"))
    df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "sample_games.parquet"))
    out, err = score(df, booster, iso)
    print("rows", len(out), "max |base+sum(contrib)-raw| =", err)
    assert err < 1e-4
    out.to_parquet(os.path.join(ROOT, "data", "processed", "sample_games_scored.parquet"), index=False)
    mm = json.load(open(os.path.join(ROOT, "reports", "model_metrics.json")))
    m = mm["models"][NAME]
    feats = feature_list(NAME)
    card = {"model": "LightGBM binary classifier, feature set (b): rating + clock + time control + board features + eval_start",
            "file": "models/lgbm_b.txt (lightgbm.Booster)", "calibrator": "models/calibrator_b.joblib (sklearn IsotonicRegression on the probability of the booster)",
            "target": "target_blunder = mover's win chance drops by >= 0.20 on that move",
            "features": feats, "categorical_features": CATS,
            "feature_preparation": "clock_ratio NaN -> 1.0; in_check as int; log_clock_start = log1p(clock_start); speed and phase as pandas Categorical with the fixed category order above (see src/lgbm_common.prepare/to_lgb_frame)",
            "training_data": {"source": "150,000 rated Lichess blitz/rapid games, September 2025 (10,021,422 moves)",
                              "split": "temporal, by game: latest 20% of games = test (never used for tuning/calibration); last 15% of the training games = validation slice, cut by game into an earlier half (early stopping + tuning) and a later half (isotonic calibration)",
                              "split_threshold_utc": mm["split_threshold_utc"], "slices": mm["slices"],
                              "training_rows": "random subsample of 5M training-period moves (RAM limit), seed 42"},
            "class_weighting": "none",
            "params": m["chosen_params"], "best_iteration": m["best_iteration"], "tuning_grid": m["tuning_grid"],
            "calibration": {"method": "isotonic regression (monotone, clipped), fitted on the calibration half of the validation slice",
                            "test_brier_uncalibrated": m["lightgbm_uncalibrated"]["brier"], "test_brier_calibrated": m["lightgbm_calibrated"]["brier"],
                            "test_ece_20bins_calibrated": m["lightgbm_calibrated"]["ece_20bins"]},
            "test_metrics": {k: {x: m[k][x] for x in ("average_precision", "roc_auc", "brier")} for k in ("baseline_logistic", "lightgbm_uncalibrated", "lightgbm_calibrated")},
            "shap": {"explainer": "TreeExplainer / pred_contrib (exact TreeSHAP)", "output_space": "log-odds of the UNCALIBRATED booster (raw score); not the calibrated probability",
                     "identity": "shap_base + sum(shap_<feature>) = raw_score; risk_uncalibrated = sigmoid(raw_score); risk = isotonic(risk_uncalibrated)",
                     "scored_file": "data/processed/sample_games_scored.parquet (columns: original sample columns without uci_moves/movetext, shap_<feature>, shap_base, raw_score, risk_uncalibrated, risk)",
                     "max_abs_reconstruction_error": err},
            "caveat": "Associations in observational data from engine-analysed games, not causal effects.",
            "versions": mm["versions"], "trained_utc_range_of_data": "2025-09 (single month)"}
    json.dump(card, open(os.path.join(mdir, "model_card.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
