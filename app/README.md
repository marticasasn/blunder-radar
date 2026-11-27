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

**The risk and the SHAP values are mocked for now.** `MockModel` is an additive log-odds model, so its SHAP values
are exact. To plug in the real model, write `data/processed/sample_games_scored.parquet` with one row per move:

```
game_id, ply                  keys (same as sample_games.parquet)
risk                          predicted blunder probability
shap_base_value               SHAP expected value (log-odds), same on every row
shap_<feature>                one SHAP value (log-odds) per feature
```

`load_model()` picks it up automatically for the bundled games. The simulator needs a live model: replace
`_load_live_model()` in `model.py` (for example a joblib LightGBM plus `shap.TreeExplainer`). A LightGBM entry in
`reports/baseline_metrics.json` (a key containing `lgbm` or `lightgbm`, with the same structure as the logistic
models) appears automatically on the About page.
