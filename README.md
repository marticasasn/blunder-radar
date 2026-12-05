# Blunder Radar

Blunder Radar estimates, at the start of every turn of a blitz or rapid chess game, the risk that the next move is a
blunder (loses at least 20 points of win chance), and explains why with SHAP, to help players choose which positions to
revisit. Built on 150,000 rated Lichess games from September 2025 (10M moves, CC0 open database).

**Authors:** Martí Casas Niubó (NIA 286164) and Pau Borrell Bullich (NIA 261160). UPF, Visual Analytics.

**Final report:** `reports/blunder_radar_report.pdf`.

## Quick start (the Streamlit app)

Tested with **Python 3.13.9** on Windows 11. Run from the folder that contains this README.
On Windows, unzip to a short path (e.g. `C:\blunder_radar`): Streamlit and its dependencies contain very long file
paths, and pip fails with "No such file or directory" in deeply nested folders unless Windows long-path support is
enabled.

Windows (PowerShell or cmd):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r app/requirements-app.txt
streamlit run app/streamlit_app.py
```

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r app/requirements-app.txt
streamlit run app/streamlit_app.py
```

The app opens at http://localhost:8501. On macOS, LightGBM needs OpenMP: `brew install libomp` if the import fails.
Unit tests: `python -m pytest -q tests`. To regenerate the EDA notebook, also `pip install -r requirements-notebook.txt`.

## Where each component lives

| component | where |
|---|---|
| **ML** | `src/` (dataset, logistic baselines, LightGBM with isotonic calibration, temporal split), trained models in `models/` (`lgbm_b.txt` + `calibrator_b.joblib` is the model used by the app), `models/model_card.json` (features, split, metrics), results in `reports/model_metrics.json` |
| **XAI** | exact TreeSHAP: per-move waterfalls and plain-language reasons in the app (Game replay, Risk simulator, Key findings Q3), global importance on the About page; `src/explain.py` -> `reports/shap_sample.parquet` and `reports/figures/` |
| **Streamlit** | `app/` (4 pages: Key findings, Game replay, Risk simulator, About the model), theme in `.streamlit/`; details in `app/README.md` |
| **Tableau** | `tableau/blunder_radar_story.twbx` (packaged workbook, opens in Tableau Desktop or Tableau Public) with the CSV extracts it uses alongside it in `tableau/` (described in `tableau/README.md`) |

Other: `notebooks/01_eda.ipynb` (executed EDA), `reports/SUMMARY.md` (findings), `tests/` (unit tests),
`Blunder_Radar_Proposal.pptx` (project proposal).

## What is not included, and how to rebuild it

`data/processed/moves.parquet` (10,021,422 moves, the full training dataset) and `data/raw/` (the selected games) are
not included because of their size. **The app does not need them**: it runs on `data/processed/sample_games.parquet`
(336 full games) and `data/processed/sample_games_scored.parquet` (their stored predictions and SHAP values), and the
Key findings / About pages read the aggregated results in `tableau/` and `reports/`.

To rebuild everything from the Lichess database (streamed from the Hugging Face dataset `Lichess/standard-chess-games`
with DuckDB; about 1-2 GB on disk), from the repository root, in the venv above:

```
python src/build_dataset.py      # scan + parse 150k games -> data/raw/selection_*.parquet, data/processed/moves.parquet, sample_games.parquet
python src/make_tableau.py       # aggregated CSVs -> tableau/
python src/train_baseline.py     # logistic baselines -> models/, reports/baseline_metrics.json
python src/train_lgbm.py         # LightGBM + isotonic calibration -> models/, reports/lgbm_metrics.json (~25 min)
python src/merge_metrics.py      # -> reports/model_metrics.json (read by the app)
python src/robustness.py         # balanced-position checks, clock x phase -> tableau/, reports/figures/
python src/explain.py            # SHAP on 20k test moves -> reports/shap_sample.parquet, reports/figures/
python src/score_sample.py       # -> data/processed/sample_games_scored.parquet, models/model_card.json
```

Pipeline options, the disk check and the exact definitions of every column (blunder, win chance, clocks, phase,
king exposure, ...) are in `reports/DATA_PIPELINE.md`.
