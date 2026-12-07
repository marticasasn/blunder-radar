<div align="center">

<img src="app/assets/logo_icon.svg" width="72" alt="">

# Blunder Radar

**How likely is a chess player to blunder on the next move, and why?**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](#quick-start)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](app/)
[![LightGBM](https://img.shields.io/badge/LightGBM-model-81B64C)](models/)
[![SHAP](https://img.shields.io/badge/SHAP-explanations-FA412D)](src/explain.py)
[![Tableau](https://img.shields.io/badge/Tableau-story-E97627)](tableau/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)
[![Data: Lichess CC0](https://img.shields.io/badge/Data-Lichess%20CC0-lightgrey?logo=lichess&logoColor=white)](https://database.lichess.org/)

<img src="docs/img/game_replay.png" width="100%" alt="Game replay before 27... Bb7: the board, a 7.1% blunder risk and the SHAP waterfall that explains it">

<sub>Game replay: 24 seconds left, Black about to play 27... Bb7. The model gives 7.1% risk, 1.7x the average move. The move was a blunder.</sub>

</div>

## Why

One move can throw away a good chess game, and a blitz or rapid player has far more games than time to review them.
Blunder Radar estimates the blunder risk at the start of every turn and explains it, so players can choose which
positions to revisit. It is a post-game review tool, built on 10 million moves from 150,000 rated Lichess games.

A **blunder** here is a move that loses at least 20 points of win chance. That is 4.25% of all moves.

## What it answers

| Question | Answer |
|---|---|
| **Q1.** How do blunder rates vary with clock, rating and game phase? | In the middlegame, moves made with under 30 s left are blunders **1.56x** as often as moves with over 2 min (8.8% vs 5.6%). In positions still in play (20-80% win chance) it is **2.06x**. Rates fall steadily with rating, and the middlegame is the riskiest phase. |
| **Q2.** Does the position improve the estimate beyond rating, clock and time control? | Yes, a lot. Adding board features and the engine evaluation takes average precision from **0.067 to 0.188** (chance is 0.043), with **ROC-AUC 0.846** on later, unseen games. |
| **Q3.** Which features make a specific position risky? | SHAP answers it move by move. Overall, the engine evaluation before the move matters most: a player who is ahead has more to lose. |

## Screenshots

**Key findings, Q3:** the three real blunders of the demo game, with the model's risk and its main reasons.

<img src="docs/img/q3_cards.png" width="100%" alt="Key findings Q3: three blunders from the demo game with their predicted risk and top SHAP reasons">

**Risk simulator:** build a situation and see how the risk changes with the clock, the ratings and the position.

<img src="docs/img/risk_simulator.png" width="100%" alt="Risk simulator: sliders for player, clock and position next to a risk gauge">

## How it works

```mermaid
flowchart LR
    A[(Lichess<br/>Sept 2025)] --> B[DuckDB +<br/>python-chess<br/>features]
    B --> C[LightGBM +<br/>isotonic<br/>calibration]
    C --> D[SHAP]
    D --> E[Streamlit app]
    B --> F[Tableau story]
```

1. **Data:** DuckDB streams six slices of the month; python-chess turns each game into one row per move.
2. **Model:** LightGBM on rating, clock, time control, board features and the engine evaluation *before* the move. The
   split is by date: the last 20% of games are the test set. Isotonic calibration keeps the percentages honest.
3. **Explanations:** exact TreeSHAP for every move, shown as a waterfall and as plain-language reasons.
4. **Output:** the Tableau story shows the observed blunder rates; the Streamlit app adds predictions and explanations.

## Quick start

Tested with **Python 3.13.9** on Windows 11. The trained model and 336 sample games are included.

```
git clone https://github.com/marticasasn/blunder-radar.git
cd blunder-radar
```

On Windows, clone to a short path (e.g. `C:\blunder_radar`): Streamlit and its dependencies contain very long file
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
Unit tests: `python -m pytest -q tests`. To run the notebooks, also `pip install -r requirements-notebook.txt`.

## Repo structure

| component | where |
|---|---|
| **ML** | `src/` (dataset, logistic baselines, LightGBM with isotonic calibration, temporal split), trained models in `models/` (`lgbm_b.txt` + `calibrator_b.joblib` is the model used by the app), `models/model_card.json` (features, split, metrics), results in `reports/model_metrics.json` |
| **XAI** | exact TreeSHAP: per-move waterfalls and plain-language reasons in the app (Game replay, Risk simulator, Key findings Q3), global importance on the About page; `src/explain.py` -> `reports/shap_sample.parquet` and `reports/figures/` |
| **Streamlit** | `app/` (4 pages: Key findings, Game replay, Risk simulator, About the model), theme in `.streamlit/`; details in `app/README.md` |
| **Tableau** | `tableau/blunder_radar_story.twbx` (packaged workbook, opens in Tableau Desktop or Tableau Public) with the CSV extracts it uses alongside it in `tableau/` (described in `tableau/README.md`) |
| **Notebooks** | [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (exploratory analysis) and [`notebooks/02_model_and_shap.ipynb`](notebooks/02_model_and_shap.ipynb) (model comparison, calibration and SHAP, step by step; runs in under a minute from a fresh clone) |

Other: `reports/SUMMARY.md` (findings), `tests/` (unit tests).

### What is not included, and how to rebuild it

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

## Data and licence

- **Code:** [MIT](LICENSE).
- **Data:** the [Lichess Open Database](https://database.lichess.org/), released under
  [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Player names are not stored; game IDs are kept so the app
  can link to Lichess.

## Limitations

- **Selected games:** only games with Lichess engine analysis are included (8.9% of rated blitz, 17.5% of rated rapid),
  so the rates may not hold for all games.
- **One month:** everything, including the test set, is from September 2025.
- **Association, not cause:** the data do not prove that time pressure causes blunders, and SHAP explains the model, not
  the player.
- **Post-game only:** the model uses the engine evaluation, which a player does not see during a game.
- **Built-in floor:** a player below 20% win chance cannot lose 20 more points, so lost positions never count as
  blunders. Repeating the analysis on 20-80% positions gives the same conclusions.

More detail in [`reports/SUMMARY.md`](reports/SUMMARY.md).

## Authors

**Martí Casas Niubó** and **Pau Borrell Bullich**

Visual Analytics, Universitat Pompeu Fabra, 2026
