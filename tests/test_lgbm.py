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


def test_scored_file_reproduces_raw_score_if_present():
    p = os.path.join(ROOT, "data", "processed", "sample_games_scored.parquet")
    if not os.path.exists(p): return
    d = pd.read_parquet(p)
    sh = [c for c in d if c.startswith("shap_") and c != "shap_base"]
    assert np.abs(d.shap_base + d[sh].sum(1) - d.raw_score).max() < 1e-3
    assert d.risk.between(0, 1).all()
    assert np.abs(1 / (1 + np.exp(-d.raw_score.astype(float))) - d.risk_uncalibrated).max() < 1e-4
