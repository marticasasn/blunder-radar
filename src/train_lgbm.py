"""Final model: LightGBM on the same temporal split and feature sets (a), (b) as the baseline.
No class weighting. Tuning/early stopping on the earlier half of a validation slice (last 15% of training games),
isotonic calibration on the later half. The test set (latest 20% of games) is only used for the final numbers."""
import argparse, json, os, platform, time
import joblib, lightgbm as lgb, numpy as np, pandas as pd, sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from lgbm_common import *
from train_baseline import calib

GRID = [dict(num_leaves=nl, min_child_samples=mc) for nl in (31, 127) for mc in (200, 2000)]
BASE = dict(objective="binary", learning_rate=0.1, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=1.0, max_bin=255, num_threads=2, verbose=-1, seed=42)


def fit_booster(Xtr, ytr, Xv, yv, params, rounds=1500):
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=[c for c in CATS if c in Xtr], free_raw_data=True)
    dv = lgb.Dataset(Xv, yv, reference=dtr)
    return lgb.train({**BASE, **params}, dtr, rounds, valid_sets=[dv],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def ece(y, p, bins=20):
    d = pd.DataFrame({"y": y, "p": p}); d["b"] = pd.qcut(d.p, bins, duplicates="drop")
    g = d.groupby("b", observed=True).agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
    return float((g.n * (g.p - g.y).abs()).sum() / g.n.sum())


def scores(y, p, speed):
    return {"average_precision": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "ece_20bins": ece(y, p),
            "by_speed": {s: {"n": int((speed == s).sum()), "average_precision": float(average_precision_score(y[speed == s], p[speed == s])),
                             "roc_auc": float(roc_auc_score(y[speed == s], p[speed == s])), "brier": float(brier_score_loss(y[speed == s], p[speed == s]))}
                         for s in sorted(set(speed))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune-rows", type=int, default=2_000_000)
    ap.add_argument("--train-rows", type=int, default=5_000_000, help="random subsample of train-period moves (RAM)")
    ap.add_argument("--out-metrics", default=os.path.join(ROOT, "reports", "model_metrics.json"))
    ap.add_argument("--models", default=os.path.join(ROOT, "models"))
    ap.add_argument("--only", default=None, help="restrict to one feature set name (debug)")
    a = ap.parse_args()
    t0 = time.time()
    thr = split_threshold()
    train = load_moves(f"epoch(utc_datetime) < {thr}", limit_rows=a.train_rows)
    fit_m, es_m, cal_m = split_games_tail(train.g.values, train.t.values)
    assert not (fit_m & es_m).any() and not (fit_m & cal_m).any() and not (es_m & cal_m).any()
    assert train.t[fit_m].max() <= train.t[es_m].min() <= train.t[es_m].max() <= train.t[cal_m].min()
    es, cal, fit = train[es_m].reset_index(drop=True), train[cal_m].reset_index(drop=True), train[fit_m].reset_index(drop=True)
    del train
    test = load_moves(f"epoch(utc_datetime) >= {thr}")
    for x, y in ((fit, es), (fit, cal), (fit, test), (es, cal), (es, test), (cal, test)):
        assert set(x.g).isdisjoint(set(y.g)), "game leakage"
    yte, spd = test.target_blunder.values, test.speed.astype(str).values
    metrics = {"split_threshold_utc": str(pd.to_datetime(thr, unit="s")), "split_threshold_utc_epoch": float(thr),
               "slices": {k: {"moves": int(len(v)), "games": int(v.g.nunique()), "blunder_rate": float(v.target_blunder.mean()),
                              "start_utc": str(pd.to_datetime(v.t.min(), unit="s")), "end_utc": str(pd.to_datetime(v.t.max(), unit="s"))}
                          for k, v in (("fit", fit), ("val_early_stopping", es), ("val_calibration", cal), ("test", test))},
               "constant_base_rate_brier_test": float(brier_score_loss(yte, np.full(len(yte), fit.target_blunder.mean()))),
               "models": {}}
    os.makedirs(a.models, exist_ok=True)
    rng = np.random.default_rng(42)
    tune_idx = np.sort(rng.choice(len(fit), min(a.tune_rows, len(fit)), replace=False))
    for name in SETS:
        if a.only and name != a.only: continue
        feats = feature_list(name)
        Xfit, Xes, Xcal, Xte = (to_lgb_frame(d, feats) for d in (fit, es, cal, test))
        # --- baseline on the exact same test set (+ isotonic on the same calibration slice, for a like-for-like Brier)
        base = joblib.load(os.path.join(a.models, f"baseline_{name}.joblib"))
        bp_te, bp_cal = base.predict_proba(test[feats])[:, 1], base.predict_proba(cal[feats])[:, 1]
        biso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(bp_cal, cal.target_blunder.values)
        # --- tune on the early-stopping slice
        tuning = []
        for prm in GRID:
            b = fit_booster(Xfit.iloc[tune_idx], fit.target_blunder.values[tune_idx], Xes, es.target_blunder.values, prm)
            ll = b.best_score["valid_0"]["binary_logloss"]
            tuning.append({**prm, "best_iteration": b.best_iteration, "val_logloss": float(ll)})
            print(name, prm, b.best_iteration, round(ll, 5), round(time.time() - t0), "s", flush=True)
        best = min(tuning, key=lambda r: r["val_logloss"])
        prm = {"num_leaves": best["num_leaves"], "min_child_samples": best["min_child_samples"]}
        booster = fit_booster(Xfit, fit.target_blunder.values, Xes, es.target_blunder.values, prm)
        raw_cal, raw_te = booster.predict(Xcal, raw_score=True), booster.predict(Xte, raw_score=True)
        p_cal, p_te = 1 / (1 + np.exp(-raw_cal)), 1 / (1 + np.exp(-raw_te))
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p_cal, cal.target_blunder.values)
        p_iso = iso.predict(p_te)
        booster.save_model(os.path.join(a.models, f"lgbm_{name[0]}.txt"))
        joblib.dump(iso, os.path.join(a.models, f"calibrator_{name[0]}.joblib"), compress=3)
        metrics["models"][name] = {
            "features": feats,
            "baseline_logistic": {**scores(yte, bp_te, spd), "note": "class_weight=balanced: probabilities inflated by design, Brier not meaningful"},
            "baseline_logistic_isotonic": {**scores(yte, biso.predict(bp_te), spd),
                "note": "isotonic fitted on the same calibration slice; baseline was trained on a random subsample of the whole training period, so this slice overlaps its training data (slightly optimistic)"},
            "lightgbm_uncalibrated": scores(yte, p_te, spd),
            "lightgbm_calibrated": scores(yte, p_iso, spd),
            "tuning_grid": tuning, "chosen_params": {**BASE, **prm}, "best_iteration": booster.best_iteration,
            "calibration_by_speed_decile": {"lightgbm_calibrated": calib(yte, p_iso, spd), "lightgbm_uncalibrated": calib(yte, p_te, spd),
                                            "baseline_logistic": calib(yte, bp_te, spd)}}
        m = metrics["models"][name]
        print(name, "AP base/lgbm", round(m["baseline_logistic"]["average_precision"], 4), round(m["lightgbm_calibrated"]["average_precision"], 4),
              "AUC", round(m["baseline_logistic"]["roc_auc"], 4), round(m["lightgbm_calibrated"]["roc_auc"], 4),
              "Brier", round(m["lightgbm_uncalibrated"]["brier"], 5), round(m["lightgbm_calibrated"]["brier"], 5), flush=True)
        del Xfit, Xes, Xcal, Xte, booster
    metrics["versions"] = {"python": platform.python_version(), "lightgbm": lgb.__version__, "sklearn": sklearn.__version__,
                           "numpy": np.__version__, "pandas": pd.__version__}
    metrics["seconds"] = round(time.time() - t0)
    json.dump(metrics, open(a.out_metrics, "w"), indent=1)


if __name__ == "__main__":
    main()
