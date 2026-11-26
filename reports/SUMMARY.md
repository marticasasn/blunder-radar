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

## Findings

* **Stronger players blunder far less, steadily.** The rate falls from about 8-9% under 800 to about 2% at 2600+, with no plateau.
* **Time pressure raises the risk, but the headline effect is smaller than expected.** Under 10 seconds the rate is 6.1% vs 3.9% with 2-5 minutes; inside the middlegame it is 8.8% under 30s vs 5.6% above 2 minutes.
* **Raw clock buckets mix time pressure with game stage.** Blitz moves with more than 5 minutes left are almost all opening moves (1.1% blunders), so always compare within a phase; the middlegame is the danger zone (5.9% vs 2.0% opening, 3.8% endgame).
* **Position matters more than clock or rating.** Adding board features and the engine evaluation almost doubles the ranking quality (AP 0.060 -> 0.105): blunders happen in sharp positions with many options, and when you are better (7.3%) rather than already worse (1.5%, partly because a lost position has little win chance left to lose).
* **Blitz and rapid look alike per move (4.2% vs 4.4%).** The small gap between the speeds is not explained here (different rating and phase mixes); the speed effect itself is small.

## Caveats and assumptions

* Only games with Lichess engine analysis are included (8.9% of blitz, 17.5% of rapid); analysed games are skewed (analysis is often requested by players who care about the game, and by tournaments), so rates may not generalise to all games.
* Evals are at the engine depth chosen by Lichess, in centipawns; mates and evals beyond +-10 pawns are capped at +-1000 cp. Ply 1 uses 0 cp as the start-position eval.
* The win-chance drop saturates: a move cannot be a blunder when the mover is already almost lost or almost won.
* Training used a random 2.4M-move subsample of the training period (RAM limit); testing used all test-period moves.
* The data are one month; all the "temporal" generalisation is within September 2025.
