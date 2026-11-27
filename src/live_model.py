"""Live LightGBM (b) model for the Streamlit risk simulator: predict() = calibrated probability, explain() = exact
TreeSHAP (LightGBM pred_contrib) in log-odds of the UNCALIBRATED booster. Needs only lightgbm, joblib, numpy, pandas.

    from live_model import LiveModel              # src/ on sys.path
    m = LiveModel.load()                          # models/lgbm_b.txt + models/calibrator_b.joblib + models/model_card.json
    m.predict(df_or_dict)                         # np.ndarray of calibrated risks
    m.explain(df_or_dict)                         # Explanation(base_value, values, data)
"""
import json, os
from dataclasses import dataclass
import joblib, lightgbm as lgb, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATS = {"speed": ["blitz", "rapid"], "phase": ["opening", "middlegame", "endgame"]}


@dataclass
class Explanation:
    """Same shape as app/blunder_radar/model.Explanation (base_value, values, data); pass that class to explain() to get it."""
    base_value: float
    values: pd.DataFrame
    data: pd.DataFrame


class LiveModel:
    is_mock = False
    name = "LightGBM (b), isotonic-calibrated"

    def __init__(self, booster, calibrator, features):
        self.booster, self.calibrator, self.features = booster, calibrator, list(features)

    @classmethod
    def load(cls, models_dir=None):
        d = models_dir or os.path.join(ROOT, "models")
        # Files are read in Python and handed to LightGBM as text/objects: no path ever reaches LightGBM's C library
        # (it breaks on some Windows paths with spaces or non-ASCII characters).
        with open(os.path.join(d, "model_card.json"), encoding="utf-8") as f: card = json.load(f)
        with open(os.path.join(d, "lgbm_b.txt"), encoding="utf-8") as f: booster = lgb.Booster(model_str=f.read())
        with open(os.path.join(d, "calibrator_b.joblib"), "rb") as f: calibrator = joblib.load(f)
        return cls(booster, calibrator, card["features"])

    def _frame(self, features):
        if isinstance(features, pd.Series): df = features.to_frame().T
        elif isinstance(features, dict): df = pd.DataFrame([features])
        else: df = pd.DataFrame(features).reset_index(drop=True)
        df = df.copy()
        if "log_clock_start" not in df and "clock_start" in df: df["log_clock_start"] = np.log1p(df["clock_start"].astype(float))
        if "win_chance_start" not in df and "eval_start" in df:   # eval_start is in PAWNS
            df["win_chance_start"] = 1 / (1 + np.exp(-0.368208 * df["eval_start"].astype(float).clip(-10, 10)))
        missing = [f for f in self.features if f not in df]
        if missing: raise KeyError(f"missing features: {missing}")
        X = df[self.features].copy()
        X["clock_ratio"] = pd.to_numeric(X["clock_ratio"], errors="coerce").fillna(1.0)
        X["in_check"] = X["in_check"].astype(int)
        for c, cats in CATS.items(): X[c] = pd.Categorical(X[c].astype(str).str.lower(), categories=cats)
        return X.astype({c: "float64" for c in X.columns if c not in CATS})

    def raw_score(self, features):
        return self.booster.predict(self._frame(features), raw_score=True)

    def predict(self, features):
        return self.calibrator.predict(1 / (1 + np.exp(-self.raw_score(features))))

    def explain(self, features, explanation_cls=Explanation):
        X = self._frame(features)
        c = self.booster.predict(X, pred_contrib=True)
        vals = pd.DataFrame(c[:, :-1], columns=self.features)
        return explanation_cls(float(c[0, -1]), vals, X.reset_index(drop=True))
