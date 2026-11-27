# Blunder Radar - Streamlit app

Run from the repo root:

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt -r app/requirements-app.txt
streamlit run app/streamlit_app.py
```

Theme: `.streamlit/config.toml` (palette) + `app/blunder_radar/theme.py` (custom CSS and Plotly template).

## Pages

1. **Game replay** (`views/replay.py`): one of the 336 bundled games in `data/processed/sample_games.parquet`.
   It shows the board, clocks, eval bar, move list, a risk timeline with the real blunders, and the SHAP waterfall of the current move.
2. **Risk simulator** (`views/simulator.py`): sliders build a start-of-turn situation. The page shows a gauge, a SHAP waterfall
   and what-if curves.
3. **About the model** (`views/about.py`): global SHAP importance, the model comparison and calibration from
   `reports/baseline_metrics.json`, the EDA figures and the limitations.

## Interfaces (`app/blunder_radar/`)

| function | where | returns |
|---|---|---|
| `load_games()` | `data.py` | `(moves, games)` DataFrames (cached) |
| `load_model()` | `model.py` | model object with `.predict` / `.explain` (cached) |
| `predict(features)` | `model.py` | `np.ndarray` of blunder probabilities, one per row |
| `explain(features)` | `model.py` | `Explanation(base_value, values, data)`, SHAP in log-odds |

`features` can be a dict, a Series or a DataFrame with the feature columns of `moves.parquet`.

**Model.** The app uses the calibrated LightGBM (b):
- the replay page reads the stored predictions + SHAP in `data/processed/sample_games_scored.parquet`;
- the simulator uses the live model from `src/live_model.py` (`models/lgbm_b.txt`, `models/calibrator_b.joblib`,
  `models/model_card.json`), loaded in `_load_live_model()`. The booster is read from a string because LightGBM fails
  to parse the file path on Windows here.

`predict()` returns the **calibrated** probability. `explain()` returns exact TreeSHAP in log-odds of the **raw**
booster, so `sigmoid(base + sum(shap))` can differ from the calibrated risk by a few points. The waterfall is drawn on the
raw scale and shows the calibrated value too when they differ by more than 1 point. The "average move" reference is the
mean predicted risk over the bundled moves (`average_risk()`), not the model baseline `sigmoid(mean log-odds)`.
If the model files or lightgbm are missing, the app falls back to `MockModel`, an additive log-odds model with exact
SHAP, and shows a "Preview model" banner.

Scored file format, one row per move:

```
game_id, ply                  keys (same as sample_games.parquet)
risk                          predicted blunder probability
shap_base_value               SHAP expected value (log-odds), same on every row
shap_<feature>                one SHAP value (log-odds) per feature
```

The About page reads `reports/model_metrics.json`, `reports/robustness_model.json`,
`tableau/clock_effect_by_phase.csv` and the figures in `reports/figures/`.
