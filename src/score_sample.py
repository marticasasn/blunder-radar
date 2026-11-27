"""Precompute risk + SHAP contributions for every move of sample_games.parquet and write models/model_card.json.
Contributions come from LightGBM pred_contrib (exact TreeSHAP, log-odds): base + sum(contributions) = raw score."""
import json, os, sys, platform
import joblib, lightgbm as lgb, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lgbm_common import *

NAME = "b_plus_board_eval"

SPEC_COLUMNS_HEAD = ["game_id", "ply", "risk", "shap_base_value"]   # app/README.md: keys, risk, base value, then shap_<feature>


def score(df, booster, iso):
    """Scored table in the exact format of app/README.md. Rows sorted by (game_id, ply)."""
    feats = feature_list(NAME)
    df = df.sort_values(["game_id", "ply"]).reset_index(drop=True)
    X = to_lgb_frame(prepare(df), feats)
    contrib = booster.predict(X, pred_contrib=True)          # (n, F+1), last column = base value
    raw = booster.predict(X, raw_score=True)
    out = df[["game_id", "ply"]].copy()
    out["risk"] = iso.predict(1 / (1 + np.exp(-raw))).astype("float64")
    out["shap_base_value"] = contrib[:, -1].astype("float64")
    for i, f in enumerate(feats): out[f"shap_{f}"] = contrib[:, i].astype("float64")
    return out, float(np.abs(contrib.sum(1) - raw).max())


def add_to_baseline_metrics(m):
    """The app's About page reads reports/baseline_metrics.json['models'] (key containing 'lgbm'): add the calibrated model (b)
    in the same structure as the logistic entries. Existing entries and top-level keys are left untouched."""
    p = os.path.join(ROOT, "reports", "baseline_metrics.json")
    bm = json.load(open(p))
    c = m["lightgbm_calibrated"]
    bm["models"]["lgbm_b_plus_board_eval"] = {
        "features": m["features"], "average_precision": c["average_precision"], "roc_auc": c["roc_auc"],
        "by_speed": {s: {k: v[k] for k in ("n", "average_precision", "roc_auc")} for s, v in c["by_speed"].items()},
        "calibration_by_speed_decile": m["calibration_by_speed_decile"]["lightgbm_calibrated"],
        "note": "LightGBM, no class weights, isotonic-calibrated: probabilities are real probabilities. Full metrics in reports/model_metrics.json."}
    json.dump(bm, open(p, "w"), indent=1)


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
                     "identity": "shap_base_value + sum(shap_<feature>) = raw score (log-odds); risk = isotonic(sigmoid(raw score)), so sigmoid(base+sum) differs slightly from risk",
                     "scored_file": "data/processed/sample_games_scored.parquet (app/README.md format: game_id, ply, risk, shap_base_value, shap_<feature> in model feature order)",
                     "max_abs_reconstruction_error": err},
            "caveat": "Associations in observational data from engine-analysed games, not causal effects.",
            "versions": mm["versions"], "trained_utc_range_of_data": "2025-09 (single month)"}
    card["live_model"] = "src/live_model.py: LiveModel.load() (lgbm_b.txt + calibrator_b.joblib + this card's feature list)"
    json.dump(card, open(os.path.join(mdir, "model_card.json"), "w"), indent=1)
    add_to_baseline_metrics(m)


if __name__ == "__main__":
    main()
