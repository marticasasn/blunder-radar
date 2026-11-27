"""Model interface for the app: load_model(), predict(features), explain(features).

The live model is the calibrated LightGBM (b) from src/live_model.py (models/lgbm_b.txt + models/calibrator_b.joblib):
predict() returns the calibrated probability, explain() exact TreeSHAP in log-odds of the UNCALIBRATED booster.
If the model files or lightgbm are missing, the app falls back to the MOCK model below.

The mock: the risk and the SHAP values come from: a hand-written additive model in log-odds whose shape
follows the findings in reports/SUMMARY.md (rating, time pressure, phase, eval, sharpness of the position). Because
it is additive, its exact (interventional) SHAP values are simply each term minus its mean over the background
sample, so the waterfalls are true SHAP values of the mock, not decorations.

Plugging in the real model
--------------------------
When data/processed/sample_games_scored.parquet exists, load_model() returns a ScoredModel that serves the stored
predictions for the bundled games (rows matched on game_id + ply). Expected columns, one row per move:

    game_id, ply, risk                  risk = predicted blunder probability in [0, 1]
    shap_base_value                     expected value of the model output (log-odds), same on every row
    shap_<feature>                      one column per feature, SHAP value in log-odds

Inputs that are not in that file (e.g. the Risk simulator) fall back to the live model, which is the mock until a
live model is added in `_load_live_model()`.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from .data import ROOT, SAMPLE_SCORED, eval_to_win_chance, load_games

# Features used by the MOCK only (all known at the start of the turn; nothing target_*). The real model's features
# come from models/model_card.json via LiveModel.
MOCK_FEATURES = ["player_rating", "rating_diff", "clock_start", "clock_ratio", "speed", "phase", "move_number",
            "total_material", "material_balance", "eval_start", "n_legal_moves", "n_captures_available",
            "in_check", "king_exposure"]

LABELS = {
    "player_rating": "Rating", "opponent_rating": "Opponent rating", "rating_diff": "Rating difference",
    "clock_start": "Clock left", "log_clock_start": "Clock left (log)", "opponent_clock": "Opponent clock",
    "clock_ratio": "Share of base time left", "clock_diff": "Clock difference", "base_seconds": "Base time",
    "increment": "Increment", "speed": "Speed", "phase": "Game phase", "move_number": "Move number",
    "total_material": "Material on board", "material_balance": "Material balance", "eval_start": "Engine eval",
    "win_chance_start": "Win chance", "n_legal_moves": "Legal moves", "n_captures_available": "Captures available",
    "in_check": "In check", "king_exposure": "King exposure",
}


def feature_label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " ").capitalize())


def format_value(name: str, v) -> str:
    """Human-readable feature value for waterfall labels (display only, used for any model)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if name == "log_clock_start":
        return f"{float(v):.2f}"
    if name in ("clock_start", "opponent_clock", "base_seconds"):
        v = float(v)
        return f"{v:.0f}s" if v < 120 else f"{v / 60:.1f} min"
    if name == "clock_diff":
        return f"{float(v):+.0f}s"
    if name == "clock_ratio":
        return f"{float(v):.0%}"
    if name in ("rating_diff", "material_balance"):
        return f"{int(v):+d}"
    if name == "eval_start":
        return f"{float(v):+.2f}"
    if name == "win_chance_start":
        return f"{float(v):.0%}"
    if name == "in_check":
        return "yes" if bool(v) else "no"
    if isinstance(v, str):
        return v
    if not isinstance(v, (int, float, np.integer, np.floating, bool, np.bool_)):
        return str(v)   # e.g. pandas Categorical values
    if float(v).is_integer():
        return f"{int(v)}"
    return f"{float(v):.2f}"


@dataclass
class Explanation:
    """SHAP explanation in log-odds. values: one row per input, one column per feature."""
    base_value: float
    values: pd.DataFrame
    data: pd.DataFrame

    def row(self, i: int = 0) -> pd.DataFrame:
        """Tidy table for one input: feature, label, value, shap (sorted by |shap|)."""
        out = pd.DataFrame({"feature": self.values.columns, "shap": self.values.iloc[i].to_numpy(dtype=float)})
        out["value"] = [self.data.iloc[i][f] if f in self.data.columns else np.nan for f in out.feature]
        out["label"] = [f"{feature_label(f)} = {format_value(f, v)}" for f, v in zip(out.feature, out.value)]
        return out.reindex(out.shap.abs().sort_values(ascending=False).index).reset_index(drop=True)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _to_frame(features) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        return features
    if isinstance(features, pd.Series):
        return features.to_frame().T
    if isinstance(features, dict):
        return pd.DataFrame([features])
    return pd.DataFrame(list(features))


class MockModel:
    """Additive log-odds model with exact SHAP. A stand-in until the trained model is plugged in."""
    name = "Mock additive model (placeholder)"
    is_mock = True
    features = MOCK_FEATURES

    def __init__(self, background: pd.DataFrame, target_rate: float):
        bg = self._prepare(background)
        terms = self._terms(bg)
        self._means = terms.mean()
        # intercept so that the mean predicted risk over the background matches the observed blunder rate
        lo, hi = -10.0, 5.0
        z = terms.sum(axis=1).to_numpy()
        for _ in range(60):
            mid = (lo + hi) / 2
            if _sigmoid(mid + z).mean() < target_rate:
                lo = mid
            else:
                hi = mid
        self.intercept = (lo + hi) / 2
        self.base_value = float(self.intercept + self._means.sum())

    @staticmethod
    def _prepare(df: pd.DataFrame) -> pd.DataFrame:
        d = pd.DataFrame(index=df.index)
        defaults = {"player_rating": 1600, "rating_diff": 0, "clock_start": 180, "clock_ratio": 0.6, "speed": "blitz",
                    "phase": "middlegame", "move_number": 25, "total_material": 55, "material_balance": 0,
                    "eval_start": 0.0, "n_legal_moves": 30, "n_captures_available": 1, "in_check": False,
                    "king_exposure": 1}
        for f, dv in defaults.items():
            d[f] = df[f] if f in df.columns else dv
        d["clock_ratio"] = pd.to_numeric(d["clock_ratio"], errors="coerce").fillna(1.0)
        d["in_check"] = d["in_check"].astype(bool)
        return d

    @staticmethod
    def _terms(d: pd.DataFrame) -> pd.DataFrame:
        """One additive log-odds term per feature."""
        r = d["player_rating"].astype(float)
        clock = d["clock_start"].astype(float).clip(lower=0)
        wc = d["eval_start"].astype(float).map(eval_to_win_chance)
        # risk peaks in balanced-to-better positions and collapses when the game is already decided
        decided = (np.abs(wc - 0.5) - 0.38).clip(lower=0)
        t = pd.DataFrame(index=d.index)
        t["player_rating"] = -0.00085 * (r - 1600) + 0.00000012 * (r - 1600) ** 2
        t["rating_diff"] = -0.0005 * d["rating_diff"].astype(float).clip(-600, 600)
        t["clock_start"] = 0.85 * np.exp(-clock / 14.0) + 0.35 * np.exp(-clock / 60.0) - 0.08 * np.log1p(clock / 60.0)
        t["clock_ratio"] = -0.45 * (d["clock_ratio"].astype(float).clip(0, 1.2) - 0.5)
        t["speed"] = np.where(d["speed"] == "rapid", 0.05, 0.0)
        t["phase"] = d["phase"].map({"opening": -0.75, "middlegame": 0.32, "endgame": -0.05}).fillna(0.0).astype(float)
        t["move_number"] = 0.18 * np.tanh((d["move_number"].astype(float) - 20) / 15)
        t["total_material"] = 0.006 * (d["total_material"].astype(float) - 55)
        t["material_balance"] = 0.025 * d["material_balance"].astype(float).clip(-15, 15)
        t["eval_start"] = 1.3 * (wc - 0.5) - 6.0 * decided
        t["n_legal_moves"] = 0.014 * (d["n_legal_moves"].astype(float) - 30)
        t["n_captures_available"] = 0.11 * np.log1p(d["n_captures_available"].astype(float))
        t["in_check"] = np.where(d["in_check"], 0.28, 0.0)
        t["king_exposure"] = 0.07 * d["king_exposure"].astype(float)
        return t

    def predict(self, features) -> np.ndarray:
        d = self._prepare(_to_frame(features))
        return _sigmoid(self.intercept + self._terms(d).sum(axis=1).to_numpy())

    def explain(self, features) -> Explanation:
        df = _to_frame(features)
        d = self._prepare(df)
        shap = self._terms(d) - self._means
        return Explanation(self.base_value, shap.reset_index(drop=True), d.reset_index(drop=True))


class ScoredModel:
    """Serves stored predictions + SHAP for the bundled games; falls back to a live model for other inputs."""
    is_mock = False

    def __init__(self, scored: pd.DataFrame, fallback):
        self.fallback = fallback
        self.name = "Trained model (scored sample)"
        self.shap_cols = [c for c in scored.columns if c.startswith("shap_") and c != "shap_base_value"]
        self.features = [c[len("shap_"):] for c in self.shap_cols]
        self.base_value = float(scored["shap_base_value"].iloc[0]) if "shap_base_value" in scored else 0.0
        self.table = scored.set_index(["game_id", "ply"]).sort_index()

    def _lookup(self, df: pd.DataFrame):
        if not {"game_id", "ply"} <= set(df.columns):
            return None
        keys = list(zip(df["game_id"], df["ply"]))
        if not all(k in self.table.index for k in keys):
            return None
        return self.table.loc[keys]

    def predict(self, features) -> np.ndarray:
        df = _to_frame(features)
        hit = self._lookup(df)
        return hit["risk"].to_numpy(dtype=float) if hit is not None else self.fallback.predict(df)

    def explain(self, features) -> Explanation:
        df = _to_frame(features)
        hit = self._lookup(df)
        if hit is None:
            return self.fallback.explain(df)
        vals = hit[self.shap_cols].copy()
        vals.columns = self.features
        return Explanation(self.base_value, vals.reset_index(drop=True), df.reset_index(drop=True))


MODELS = ROOT / "models"


class _LiveAdapter:
    """Wraps src/live_model.LiveModel so explain() returns this module's Explanation."""
    is_mock = False

    def __init__(self, live):
        self.live = live
        self.name = live.name
        self.features = list(live.features)

    def predict(self, features) -> np.ndarray:
        return np.asarray(self.live.predict(_to_frame(features)), dtype=float)

    def explain(self, features) -> Explanation:
        return self.live.explain(_to_frame(features), explanation_cls=Explanation)


def _load_real_model():
    """LiveModel from src/live_model.py. The booster is read from a string: on Windows, LightGBM fails to parse
    models/lgbm_b.txt when given the file path (path with spaces), while the same text loads fine."""
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import joblib
    import lightgbm as lgb
    from live_model import LiveModel

    card = json.loads((MODELS / "model_card.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_str=(MODELS / "lgbm_b.txt").read_text(encoding="utf-8"))
    return _LiveAdapter(LiveModel(booster, joblib.load(MODELS / "calibrator_b.joblib"), card["features"]))


def _load_live_model(background: pd.DataFrame, rate: float):
    """Model used for arbitrary inputs (the simulator): the real calibrated LightGBM, or the mock as a fallback."""
    try:
        return _load_real_model()
    except Exception as e:  # missing files / lightgbm not installed -> keep the app usable
        mock = MockModel(background, rate)
        mock.load_error = f"{type(e).__name__}: {e}"
        return mock


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    moves, _ = load_games()
    live = _load_live_model(moves, float(moves["target_blunder"].mean()))
    if SAMPLE_SCORED.exists():
        return ScoredModel(pd.read_parquet(SAMPLE_SCORED), fallback=live)
    return live


def predict(features) -> np.ndarray:
    """Blunder probability for each input row (dict, Series or DataFrame of features)."""
    return load_model().predict(features)


def explain(features) -> Explanation:
    """SHAP values (log-odds) for each input row."""
    return load_model().explain(features)


@st.cache_data(show_spinner="Scoring the sample games...")
def score_sample() -> pd.DataFrame:
    """Risk for every move of the bundled games (cached)."""
    moves, _ = load_games()
    out = moves[["game_id", "ply"]].copy()
    out["risk"] = predict(moves)
    return out


@st.cache_data(show_spinner=False)
def average_risk() -> float:
    """Average predicted risk of the model over all moves of the bundled games: the reference 'average move'."""
    return float(score_sample()["risk"].mean())


@st.cache_data(show_spinner="Computing global SHAP importance...")
def global_importance() -> pd.DataFrame:
    """Mean |SHAP| per feature over all moves of the bundled games."""
    moves, _ = load_games()
    ex = explain(moves)
    imp = ex.values.abs().mean().sort_values(ascending=True)
    signed = ex.values.mean()
    return pd.DataFrame({"feature": imp.index, "label": [feature_label(f) for f in imp.index],
                         "mean_abs_shap": imp.to_numpy(), "mean_shap": signed[imp.index].to_numpy()})
