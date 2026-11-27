# Blunder Radar

UPF Visual Analytics project: when do chess players blunder? We build a move-level dataset from rated Lichess
blitz and rapid games (CC0 open database) that carry engine evaluations and clocks, and relate the probability of a
blunder (a move that drops the mover's win chance by >= 20 points) to what the player knew at the start of the turn:
time left, rating, time control, game phase, material and board features.

## Layout

```
src/            data pipeline, aggregates, baseline and LightGBM models, robustness, SHAP (app/ and .streamlit/ belong to the Streamlit app)
data/raw/       selection of games (gitignored; on the server a symlink to a big volume)
data/processed/ moves.parquet (gitignored, ~10M rows) and sample_games.parquet (committed, ~300 full games)
notebooks/      01_eda.ipynb (executed)
reports/        figures/, baseline_metrics.json, model_metrics.json, robustness_model.json, shap_sample.parquet, SUMMARY.md
tableau/        CSV extracts for Tableau (see tableau/README.md)
models/         baseline logistic regressions (joblib), lgbm_a/b.txt, calibrators, model_card.json
```

## Run the pipeline

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python src/build_dataset.py                 # scan + parse -> data/raw/selection_*.parquet, data/processed/moves.parquet
python -m pytest -q tests                   # unit tests
python src/make_tableau.py                  # tableau/ extracts
python src/train_baseline.py                # models/ + reports/baseline_metrics.json
python src/train_lgbm.py                    # LightGBM + isotonic calibration -> models/, reports/lgbm_metrics.json (~25 min)
python src/merge_metrics.py                 # baseline_metrics.json + lgbm_metrics.json -> reports/model_metrics.json (what the app reads; idempotent)
python src/robustness.py                    # 20-80% robustness + clock x phase -> tableau/, reports/figures/
python src/explain.py                       # SHAP on 20k test moves -> reports/shap_sample.parquet, figures
python src/score_sample.py                  # data/processed/sample_games_scored.parquet + models/model_card.json
```

Source: Hugging Face dataset `Lichess/standard-chess-games`, queried with DuckDB over HTTPS (no month is downloaded:
only the needed columns of a few parquet files are streamed). Default month: 2025-09. The scan reads 6 evenly spaced
files of the month (so the data span the whole month), keeps rated blitz/rapid games with `[%eval` and `[%clk`,
25k per file, 150k in total. Coverage of evals/clocks by speed is measured on all scanned games before filtering
(`reports/scan_stats.json`).

Options: `--year --month --n-games --spread-files --raw-dir --processed-dir --sample-dir --workers (max 2)
--min-free-gb --skip-scan`. Paths can also come from `BR_RAW` / `BR_PROCESSED`.

**Disk check.** `--min-free-gb` (default 20) is checked on the filesystem that receives the raw data and the run stops
with a clear message if there is less free space. The real footprint is only ~1-2 GB (the selection plus
moves.parquet) because we stream from Hugging Face. On the shared server the run uses `--min-free-gb 5`.

## Definitions

* **Speed** (Lichess rule): estimated duration = base + 40 x increment seconds; < 30 ultrabullet, < 180 bullet,
  < 480 blitz, < 1500 rapid, else classical (the Lichess `Speed` ranges 0-29, 30-179, 180-479, 480-1499).
  Checked against the `Event` label of every scanned game: 0 mismatches for blitz/rapid.
* **Rated**: every game whose `Event` is not "Casual ...". Includes arena/swiss tournament games.
* **Eval**: computed in centipawns from the mover's view (mate scores and anything beyond +-10 pawns capped at +-1000 cp),
  but **stored in PAWNS (cp / 100, range -10..+10) in `eval_start` of moves.parquet and sample_games.parquet**.
  `eval_start` is the eval annotated after the previous ply; at ply 1 the start position convention is 0.
* **win_chance** = 1 / (1 + exp(-0.00368208 x cp)) (= exp(-0.368208 x pawns)). **target_drop** = win_chance_start - win_chance_after (mover's
  view). **target_blunder** = 1 if target_drop >= 0.20.
* **Clock at start of turn** = the mover's clock after their previous move (base time at their first move);
  `opponent_clock` = the opponent's clock after their last move (base at ply 1). Clocks include increments.
* **Phase** (by material): endgame if non-pawn material of both sides (N=B=3, R=5, Q=9) <= 26; otherwise opening if
  move_number <= 10; otherwise middlegame. `total_material` / `material_balance` count pawns=1 too, kings excluded
  (balance from the mover's view; start position total = 78).
* **king_exposure**: number of squares of the 3x3 zone around the mover's king (king square + adjacent squares)
  attacked by the opponent.
* **Missing evals**: a move row is kept only if the eval before and after the move and both clocks are present;
  otherwise it is skipped (counted in `parse_stats.json`, ~0.5% of plies). Games that python-chess cannot replay are
  dropped whole. All columns computed from the post-move evaluation are prefixed `target_` and are never features.
  `played_uci` identifies the move played (not a feature). `clock_ratio` is null for increment-only controls (base 0).

## sample_games.parquet layout

One file, one row per move (same columns as moves.parquet) plus game-level columns repeated on each row:
`result, termination, eco, opening, event, white_elo, black_elo, uci_moves` (all UCI moves of the game, space
separated) and `movetext` (the PGN movetext with evals and clocks). Group by `game_id` to get a game.
