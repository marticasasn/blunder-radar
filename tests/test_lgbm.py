import os, sys
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lgbm_common import split_games_tail
ROOT = os.path.join(os.path.dirname(__file__), "..")


def _moves(n_games=200, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.permutation(n_games) * 10.0
    lens = rng.integers(20, 80, n_games)
    return np.repeat(np.arange(n_games), lens), np.repeat(t, lens)


def test_split_is_by_game_disjoint_and_at_the_end():
    g, t = _moves()
    fit, es, cal = split_games_tail(g, t, frac=0.15)
    assert not (fit & es).any() and not (fit & cal).any() and not (es & cal).any()
    assert (fit | es | cal).all()
    for a, b in ((fit, es), (es, cal)):
        assert set(g[a]).isdisjoint(set(g[b]))
        assert t[a].max() < t[b].min()          # chronological: later slice starts after the earlier one ends
    n = len(set(g))
    assert abs(len(set(g[es | cal])) - round(n * 0.15)) <= 1


def test_shap_contributions_reproduce_raw_score():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(2000, 4)), columns=list("abcd"))
    y = (X.a + rng.normal(size=2000) > 1).astype(int)
    b = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 8}, lgb.Dataset(X, y), 30)
    c = b.predict(X, pred_contrib=True)
    assert np.abs(c.sum(1) - b.predict(X, raw_score=True)).max() < 1e-6


def _spec_names():
    """Column spec parsed from the code block in app/README.md."""
    txt = open(os.path.join(ROOT, "app", "README.md"), encoding="utf-8").read()
    block = txt[txt.index("```\ngame_id, ply"):].split("```")[1]
    return block


def test_scored_file_matches_app_readme_spec():
    p = os.path.join(ROOT, "data", "processed", "sample_games_scored.parquet")
    if not os.path.exists(p) or not os.path.exists(os.path.join(ROOT, "app", "README.md")): return
    block = _spec_names()
    for token in ("game_id, ply", "risk", "shap_base_value", "shap_<feature>"): assert token in block
    import json
    d = pd.read_parquet(p)
    feats = json.load(open(os.path.join(ROOT, "models", "model_card.json")))["features"]
    assert list(d.columns) == ["game_id", "ply", "risk", "shap_base_value"] + [f"shap_{f}" for f in feats]
    s = pd.read_parquet(os.path.join(ROOT, "data", "processed", "sample_games.parquet"), columns=["game_id", "ply"])
    assert len(d) == len(s) and not d.duplicated(["game_id", "ply"]).any()
    assert set(zip(d.game_id, d.ply)) == set(zip(s.game_id, s.ply))          # same keys as sample_games
    assert d.ply.dtype == s.ply.dtype and d.risk.dtype == "float64"
    assert d.risk.between(0, 1).all() and d.shap_base_value.nunique() == 1 and not d.isna().any().any()
    # SHAP + base reproduces the live booster's raw score, and risk = calibrator(sigmoid(raw))
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from live_model import LiveModel
    full = pd.read_parquet(os.path.join(ROOT, "data", "processed", "sample_games.parquet")).sort_values(["game_id", "ply"]).reset_index(drop=True)
    m = LiveModel.load()
    raw = m.raw_score(full.head(500))
    sh = [c for c in d if c.startswith("shap_") and c != "shap_base_value"]
    assert np.abs(d.shap_base_value.iloc[:500] + d[sh].iloc[:500].sum(1) - raw).max() < 1e-6
    assert np.abs(m.predict(full.head(500)) - d.risk.iloc[:500]).max() < 1e-9


def test_live_model_loads_from_path_with_spaces(tmp_path):
    import shutil
    d = tmp_path / "my models dir" / "sub folder"
    d.mkdir(parents=True)
    for f in ("lgbm_b.txt", "calibrator_b.joblib", "model_card.json"):
        if not os.path.exists(os.path.join(ROOT, "models", f)): return
        shutil.copy(os.path.join(ROOT, "models", f), d / f)
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from live_model import LiveModel
    m = LiveModel.load(str(d))
    full = pd.read_parquet(os.path.join(ROOT, "data", "processed", "sample_games.parquet")).sort_values(["game_id", "ply"]).reset_index(drop=True)
    x = full.sample(5, random_state=1)
    sc = pd.read_parquet(os.path.join(ROOT, "data", "processed", "sample_games_scored.parquet"))
    assert np.abs(m.predict(x) - sc.loc[x.index, "risk"].values).max() < 1e-9


def test_merge_metrics_idempotent_and_structure():
    import json, copy
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from merge_metrics import merge
    rep = os.path.join(ROOT, "reports")
    b = json.load(open(os.path.join(rep, "baseline_metrics.json")))
    g = json.load(open(os.path.join(rep, "lgbm_metrics.json")))
    b0, g0 = copy.deepcopy(b), copy.deepcopy(g)
    m1 = merge(b, g)
    assert b == b0 and g == g0                          # inputs untouched
    assert merge(b, g) == m1                            # same inputs, same output
    assert merge(b, m1) == m1                           # re-merging an already merged file changes nothing
    assert json.load(open(os.path.join(rep, "model_metrics.json"))) == m1   # committed file is up to date
    for name in b["models"]:                            # structure about.py reads, baselines and LightGBM both present
        mm = m1["models"][name]
        assert {"baseline_logistic", "baseline_logistic_isotonic", "lightgbm_calibrated", "lightgbm_uncalibrated",
                "calibration_by_speed_decile"} <= set(mm)
        assert name in m1["baseline_file"]["models"]
    assert "test" in m1["slices"] and "fit" in m1["slices"]
    bad = copy.deepcopy(b); bad["test_moves"] += 1
    try: merge(bad, g); raise AssertionError("should reject mismatched test sets")
    except ValueError: pass


def test_each_training_script_writes_its_own_file():
    for script, own in (("train_baseline.py", "baseline_metrics.json"), ("train_lgbm.py", "lgbm_metrics.json")):
        src = open(os.path.join(ROOT, "src", script)).read()
        assert own in src and "model_metrics.json" not in src.split("out-metrics")[1].split("\n")[0]
