# Blunder Radar - summary

**Data.** 150,000 rated blitz and rapid Lichess games from September 2025 (6 chronological slices spread over the
month), all with engine evals and clocks; 10,021,422 moves (blitz 6.21M, rapid 3.82M). A "blunder" is a move that
drops the mover's win chance by 20 points or more (Lichess formula, evals capped at +-10 pawns).
Overall blunder rate: **4.25%** (blitz 4.17%, rapid 4.37%). Only 0.44% of plies were dropped for missing evals/clocks.

**Eval coverage of rated games (before filtering).** Blitz 8.9%, rapid 17.5%, bullet 5.3%, ultrabullet 6.4%,
classical 33.1%. Clock coverage is 98-99% everywhere. Evals come from Lichess server analysis, which is requested for
a small share of games, so the dataset is not a random sample of all games (see caveats).

| Rating | Blunder rate | | Clock at start of turn | Blunder rate |
|---|---|---|---|---|
| <1200 | 6.28% | | <10s | 6.1% |
| 1200-1599 | 4.7% | | 10-30s | 5.4% |
| 1600-1999 | 3.77% | | 30-60s | 5.1% |
| 2000-2399 | 2.88% | | 1-2min | 5.1% |
| 2400+ | 2.24% | | 2-5min / >5min | 3.9% / 4.0% |

Exact per-band numbers with 95% CIs: `tableau/by_rating_band.csv`. Phase: opening 2.0%, middlegame 5.9%, endgame 3.8%.

**Baseline (temporal split: games before 2025-09-24 19:38 UTC for training, the last 20% of games = 30,002 games /
2.0M moves for testing).** Logistic regression, class_weight balanced (probabilities are inflated by design; look at
ranking and calibration shape):
(a) rating + clock + time control: average precision 0.060, ROC-AUC 0.623;
(b) plus board features and eval_start: average precision 0.105, ROC-AUC 0.741 (base rate 4.3%, so AP is ~2.4x chance).
Both behave the same in blitz and rapid. Calibration deciles are monotone: in (b) blitz, the lowest-risk decile
has a 0.2% observed blunder rate and the highest 11.9%.

**Final model: LightGBM (no class weights, probabilities calibrated).** Same split and feature sets as the baseline.
Early stopping and a small grid (num_leaves 31/127 x min_child_samples 200/2000; chosen 31 / 2000, 659 trees for (b),
100 for (a); the grid was nearly flat) used the earlier half of a validation slice made of the last 15% of the
training games (cut by game, chronological); isotonic calibration used the later half. The test set was never used for
tuning or calibration. Training used a random 5M-move subsample of the training period (RAM limit).
Test set: 30,002 games / 2,004,919 moves, identical for baseline and LightGBM (baseline re-scored on it; base rate 4.29%).

| Model (test set) | Average precision | ROC-AUC | Brier |
|---|---|---|---|
| Constant base rate | 0.043 | 0.500 | 0.0411 |
| (a) Logistic baseline (balanced weights) | 0.060 | 0.623 | 0.240 (inflated by design) / 0.0408 after isotonic |
| (a) LightGBM, calibrated | 0.067 | 0.657 | 0.0406 |
| (b) Logistic baseline (balanced weights) | 0.105 | 0.741 | 0.210 (inflated by design) / 0.0398 after isotonic |
| (b) LightGBM, calibrated | **0.188** | **0.846** | **0.0374** |

Plain reading: with board features and the engine eval, LightGBM nearly doubles the baseline's average precision
(0.105 -> 0.188, about 4.4x chance) and lifts ROC-AUC from 0.74 to 0.85. Without them (a) the gain is small
(0.060 -> 0.067): rating, clock and time control alone can hardly tell which moves are blunders. The nonlinearity
that LightGBM adds matters mostly through eval and position, not through clock or rating. Calibration is good:
for (b), blitz deciles run from 0.0% predicted / 0.01% observed to 18.9% / 19.0% (rapid 19.6% / 19.4%), with 20-bin
expected calibration error 0.001; per-speed tables in `reports/model_metrics.json`. The raw booster was already
well calibrated, so isotonic changes Brier by < 0.00001; it slightly lowers AP (0.193 -> 0.188) because it creates ties.
The "isotonic baseline" Brier is slightly optimistic (the baseline's training subsample overlaps the calibration slice).
Per speed, (b) LightGBM: blitz AP 0.185 / AUC 0.845, rapid AP 0.193 / AUC 0.848.

**Robustness to target saturation (positions with win chance 20-80% only, 67% of moves).**
* Rates by phase and clock *rise* in balanced positions (a blunder is possible in both directions there): overall base rate 4.9% vs 4.3%.
  By side: balanced 40-60% 3.8%, better 60-80% 9.8%, worse 20-40% 3.3%, winning >80% 5.6%, lost <20% exactly 0% (impossible by construction: the saturation).
* Clock effect inside balanced positions is larger, not smaller: under 10 seconds 11.3% vs 4.2% with more than 5 minutes
  (overall 6.1% vs 4.0%).
* Within phase (clock <30s vs >2 min, 95% CI by game bootstrap, 500 resamples; Wilson in the CSV): middlegame 8.8% vs 5.6% overall (ratio 1.56, CI 1.52-1.59),
  13.6% vs 6.6% in balanced positions (ratio 2.06, CI 2.01-2.10); endgame 4.5% vs 3.5% (ratio 1.26) and 8.3% vs 6.5% balanced (ratio 1.27);
  opening: no usable evidence (almost no opening moves are played with under 30s: n = 905; ratio CI 0.48-1.33).
  So the clock effect survives within phases and within balanced positions; it is strong in the middlegame, modest in the endgame, absent/untestable in the opening.
  The bootstrap CIs are only slightly wider than Wilson ones, so game-level correlation is not the issue; the limit is the single observational month.
* Model AP on balanced positions (test): (b) LightGBM 0.193 (base rate 4.9%), baseline 0.136; (a) LightGBM 0.100, baseline 0.102.
  So the gain of the position-aware model holds in balanced positions (AP ratio ~4x chance), but (a) is no better than the baseline there:
  rating + clock alone give about 2x chance. (AP here is for the uncalibrated booster, 0.1928 vs 0.1879 calibrated on all positions.)

**What drives the model (SHAP, TreeExplainer, 20k random test moves, model (b), log-odds of the uncalibrated booster).**
Ranking by mean |SHAP|: eval_start 1.50 (in pawns), move_number 0.56, win_chance_start 0.54, player_rating 0.31, king_exposure 0.26,
material_balance 0.25, clock_ratio 0.18 ... clock_start 0.04. Position and eval dominate; rating is the main player-level factor
(higher rating lowers risk); n_legal_moves and king_exposure add risk when high. The clock is spread over several correlated features
(clock_ratio, clock_start, log_clock_start, clock_diff, opponent_clock), so clock_start alone looks unimportant; read them together.
In a tree model with correlated features, SHAP splits credit arbitrarily among them: do not read single-feature SHAP as a causal effect.
SHAP of a given move is in log-odds; the calibrated probability is a monotone transform of the raw score.

## Findings

* **Stronger players blunder far less, steadily.** The rate falls from about 8-9% under 800 to about 2% at 2600+, with no plateau.
* **Time pressure raises the risk, but the headline effect is smaller than expected.** Under 10 seconds the rate is 6.1% vs 3.9% with 2-5 minutes; inside the middlegame it is 8.8% under 30s vs 5.6% above 2 minutes.
* **Raw clock buckets mix time pressure with game stage.** Blitz moves with more than 5 minutes left are almost all opening moves (1.1% blunders), so always compare within a phase; the middlegame is the danger zone (5.9% vs 2.0% opening, 3.8% endgame).
* **Position matters more than clock or rating.** Adding board features and the engine evaluation almost doubles the ranking quality of the baseline (AP 0.060 -> 0.105), and with LightGBM it triples it (0.067 -> 0.188), while rating, clock and time control alone stay close to chance: blunders happen in sharp positions with many options, and when you are better (7.3%) rather than already worse (1.5%, partly because a lost position has little win chance left to lose).
* **The clock effect is not an artefact of game stage or of saturated positions.** Inside the middlegame and inside balanced (20-80%) positions the low-clock penalty is as large or larger (middlegame, balanced: 13.6% under 30s vs 6.6% above 2 min). It is modest in the endgame and cannot be tested in the opening. It is an association in analysed games, not proof that time pressure causes blunders.
* **Blitz and rapid look alike per move (4.2% vs 4.4%).** The small gap between the speeds is not explained here (different rating and phase mixes); the speed effect itself is small.

## Caveats and assumptions

* Only games with Lichess engine analysis are included (8.9% of blitz, 17.5% of rapid); analysed games are skewed (analysis is often requested by players who care about the game, and by tournaments), so rates may not generalise to all games.
* Evals are at the engine depth chosen by Lichess (computed in centipawns, stored as `eval_start` in pawns); mates and evals beyond +-10 pawns are capped at +-10 pawns. Ply 1 uses 0 as the start-position eval.
* The win-chance drop saturates: a move cannot be a blunder when the mover is already almost lost (0 blunders among 1.49M moves below 20% win chance) or almost won. The robustness section repeats the main results on 20-80% positions only; the conclusions hold.
* Model training used a 5M-move subsample (3.4M after the validation split); the baseline used its own 2.4M subsample. Tuning grid was small (4 settings, nearly identical validation loss), so more tuning would add little.
* The data are one month; all the "temporal" generalisation is within September 2025.

## Using the trained model (app and scripts)

* `models/lgbm_b.txt` (LightGBM booster, feature set (b)), `models/calibrator_b.joblib` (sklearn isotonic regression on the booster probability),
  `models/model_card.json` (ordered `features`, split, params, metrics, versions). Same trio for (a): `lgbm_a.txt`, `calibrator_a.joblib`.
* `data/processed/sample_games_scored.parquet`: `game_id, ply, risk, shap_base_value, shap_<feature>...` as specified in `app/README.md`.
  `risk` is the calibrated probability; `shap_base_value + sum(shap_*)` is the raw log-odds of the uncalibrated booster, so
  `sigmoid(base + sum)` differs slightly from `risk` (isotonic step).
* Eval inputs are in pawns. `src/live_model.py` wraps everything (missing `log_clock_start` / `win_chance_start` are derived):

```python
import sys; sys.path.insert(0, "src")           # repo root
from live_model import LiveModel
m = LiveModel.load()                              # needs lightgbm, joblib, pandas, numpy
risk = m.predict(moves_df)                        # calibrated probabilities, one per row (dict/Series/DataFrame accepted)
ex = m.explain(moves_df)                          # .base_value, .values (SHAP, log-odds, one column per feature), .data
# for the app: m.explain(x, explanation_cls=blunder_radar.model.Explanation)
```
