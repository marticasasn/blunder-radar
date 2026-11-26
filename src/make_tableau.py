"""Write Tableau-ready extracts to tableau/: aggregated CSVs + a seeded 200k-row sample of moves."""
import argparse, json, os, sys
import duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregates import all_breakdowns, drop_histogram

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = ["game_id", "utc_datetime", "ply", "side", "speed", "base_seconds", "increment", "player_rating",
            "opponent_rating", "rating_diff", "clock_start", "opponent_clock", "clock_ratio", "clock_diff",
            "move_number", "phase", "material_balance", "total_material", "n_legal_moves", "in_check",
            "n_captures_available", "king_exposure", "eval_start", "win_chance_start"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", default=os.path.join(ROOT, "data", "processed", "moves.parquet"))
    ap.add_argument("--scan-stats", default="/mnt/HC_Volume_107397143/blunder-radar/processed/scan_stats.json")
    ap.add_argument("--out", default=os.path.join(ROOT, "tableau"))
    ap.add_argument("--sample", type=int, default=200_000); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for name, df in all_breakdowns(a.moves).items():
        df.round(6).to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    drop_histogram(a.moves).round(6).to_csv(os.path.join(a.out, "target_drop_hist.csv"), index=False)
    if os.path.exists(a.scan_stats):
        import pandas as pd
        cov = pd.DataFrame(json.load(open(a.scan_stats))["coverage_by_speed"]).T.reset_index().rename(columns={"index": "speed"})
        cov.to_csv(os.path.join(a.out, "coverage_by_speed.csv"), index=False)
    con = duckdb.connect(); con.execute("set threads=2; set memory_limit='1GB'")
    cols = ", ".join(FEATURES)
    # fixed-seed reservoir sample (repeatable with threads=1 semantics via setseed + hash-free ordering)
    con.execute("set threads=1")
    con.execute(f"""copy (select {cols}, target_blunder from read_parquet('{a.moves}')
                    using sample reservoir({a.sample} rows) repeatable ({a.seed}))
                    to '{os.path.join(a.out, 'moves_sample_200k.csv')}' (header, delimiter ',')""")
    for f in sorted(os.listdir(a.out)):
        print(f, round(os.path.getsize(os.path.join(a.out, f)) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
