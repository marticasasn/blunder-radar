"""Merge the metrics files of the training scripts into reports/model_metrics.json (the file the app reads).
Each script writes only its own file: train_baseline.py -> baseline_metrics.json, train_lgbm.py -> lgbm_metrics.json.
The output is a pure function of those two inputs, so running it again changes nothing.
Structure = lgbm_metrics.json (slices, models.<set>.baseline_logistic / baseline_logistic_isotonic / lightgbm_*, ...)
plus a `baseline_file` block with the numbers from baseline_metrics.json, checked against the re-scored baseline."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(ROOT, "reports")


def merge(baseline, lgbm, tol=1e-6):
    out = json.loads(json.dumps(lgbm))                      # deep copy, inputs untouched
    if baseline["test_moves"] != lgbm["slices"]["test"]["moves"] or baseline["split_threshold_utc_epoch"] != lgbm["split_threshold_utc_epoch"]:
        raise ValueError("baseline and LightGBM metrics come from different test sets / splits")
    bf = {k: baseline[k] for k in ("split_threshold_utc", "train_moves_used", "train_games", "test_moves", "test_games",
                                   "train_blunder_rate", "test_blunder_rate")}
    bf["models"] = {}
    for name, m in baseline["models"].items():
        rescored = lgbm["models"].get(name, {}).get("baseline_logistic")
        if rescored and (abs(rescored["average_precision"] - m["average_precision"]) > tol or abs(rescored["roc_auc"] - m["roc_auc"]) > tol):
            raise ValueError(f"baseline {name}: baseline_metrics.json and the LightGBM script's re-scoring disagree")
        bf["models"][name] = {"features": m["features"], "average_precision": m["average_precision"], "roc_auc": m["roc_auc"], "by_speed": m["by_speed"]}
    out["baseline_file"] = bf
    return out


def main(rep=REP):
    b = json.load(open(os.path.join(rep, "baseline_metrics.json")))
    g = json.load(open(os.path.join(rep, "lgbm_metrics.json")))
    json.dump(merge(b, g), open(os.path.join(rep, "model_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
