# Tableau extracts

The Tableau story is `blunder_radar_story.twbx` (packaged workbook: it embeds its data and opens in Tableau Desktop or
Tableau Public). The CSV files it was built from are in this folder.

All aggregated files share: `count` (moves), `blunders` (moves with target_blunder = 1), `rate` = blunders / count,
`ci_low` / `ci_high` = 95% Wilson confidence interval of the rate. Data: 150,000 rated blitz/rapid Lichess games from
September 2025 (10,021,422 moves). Regenerate with `python src/make_tableau.py`.

| file | grouping columns |
|---|---|
| `by_clock_bucket.csv` | `clock_bucket`: <10s, 10-30s, 30-60s, 1-2min, 2-5min, >5min (mover's clock at start of turn) |
| `by_rating_band.csv` | `rating_band`: 200-point bands of the mover's rating (<600 ... 2800+) |
| `by_phase.csv` | `phase`: opening / middlegame / endgame (material rule in `reports/DATA_PIPELINE.md`) |
| `by_speed.csv` | `speed`: blitz / rapid |
| `by_clock_bucket_speed.csv` | `clock_bucket` x `speed` |
| `coverage_by_speed.csv` | `speed`, `games`, `with_eval`, `with_clk`, `with_both`, `eval_pct`, `clk_pct`, `both_pct` (all rated games scanned, before filtering) |
| `target_drop_hist.csv` | `bin_start` (bin width 0.02 of win-chance drop), `count` |

`moves_sample_200k.csv`: seeded (42) random sample of 200,000 moves from moves.parquet, feature columns plus the label
`target_blunder`. Columns: game_id, utc_datetime, ply, side, speed, base_seconds, increment, player_rating,
opponent_rating, rating_diff, clock_start (s), opponent_clock (s), clock_ratio (clock_start / base; empty if base = 0),
clock_diff, move_number, phase, material_balance (mover minus opponent, pawns=1 ... queen=9), total_material,
n_legal_moves, in_check, n_captures_available, king_exposure (opponent-attacked squares in the 3x3 zone around the
mover's king), eval_start (pawns, mover's view, capped at +-10), win_chance_start, target_blunder (1 = the move dropped
the mover's win chance by >= 0.20). Sampled moves are independent draws, so several can come from the same game.

Robustness files (model/target-saturation checks; `subset` = `all` or `balanced_0.2_0.8`, i.e. win_chance_start between 0.2 and 0.8):

* `robustness_rates.csv`: `subset`, `dimension` (eval_side / clock_bucket / phase), `group`, count, blunders, rate, Wilson 95% CI. `eval_side` uses win_chance_start bins (lost <20%, worse 20-40%, balanced 40-60%, better 60-80%, winning >80%).
* `clock_by_phase.csv`: clock bucket x phase, `rate`, `wilson_low/high` (moves independent) and `boot_game_low/high` (95% bootstrap over whole games, 500 resamples, seed 42). Cells with few moves (opening under 1 min) are not reliable.
* `clock_effect_by_phase.csv`: per phase, rate with clock < 30s vs >= 2 min, ratio and difference (points) with game-bootstrap CIs.
