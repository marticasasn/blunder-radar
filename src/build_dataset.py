"""Blunder Radar data pipeline (one command: python src/build_dataset.py).

1. scan   : stream a Lichess month from Hugging Face (Lichess/standard-chess-games) with DuckDB,
            file by file, until ~N rated blitz/rapid games with [%eval] and [%clk] are collected.
2. parse   : python-chess -> one row per move (features at start of turn + target_* labels).
3. outputs : moves.parquet (not committed) and data/processed/sample_games.parquet (committed).
"""
import argparse, json, os, shutil, sys, time, zlib
from multiprocessing import Pool

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_timecontrol, classify_speed
from parse_game import process_game, COLUMNS

HF = "https://huggingface.co/datasets/Lichess/standard-chess-games/resolve/main/data/year={y}/month={m:02d}/train-{i:05d}-of-{n:05d}.parquet"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCHEMA = pa.schema([
    ("game_id", pa.string()), ("utc_datetime", pa.timestamp("s")), ("ply", pa.int16()), ("side", pa.string()),
    ("speed", pa.string()), ("base_seconds", pa.int32()), ("increment", pa.int32()),
    ("player_rating", pa.int16()), ("opponent_rating", pa.int16()), ("rating_diff", pa.int16()),
    ("clock_start", pa.float32()), ("opponent_clock", pa.float32()), ("clock_ratio", pa.float32()),
    ("clock_diff", pa.float32()), ("move_number", pa.int16()), ("phase", pa.string()),
    ("material_balance", pa.int16()), ("total_material", pa.int16()), ("n_legal_moves", pa.int16()),
    ("in_check", pa.bool_()), ("n_captures_available", pa.int16()), ("king_exposure", pa.int8()),
    ("eval_start", pa.float32()), ("win_chance_start", pa.float32()), ("played_uci", pa.string()),
    ("target_eval_after", pa.float32()), ("target_win_chance_after", pa.float32()),
    ("target_drop", pa.float32()), ("target_blunder", pa.int8()),
])
GAME_COLS = ["result", "termination", "eco", "opening", "event", "white_elo", "black_elo", "uci_moves", "movetext"]


def free_gb(path):
    os.makedirs(path, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


# ---------------------------------------------------------------- scan
def scan(args):
    raw = args.raw_dir
    out_path = os.path.join(raw, f"selection_{args.year}-{args.month:02d}.parquet")
    n_files = args.n_files
    con = duckdb.connect()
    con.execute(f"set threads={args.threads}; set memory_limit='1GB'")
    cov = {}   # speed -> [games, with_eval, with_clk, with_both]
    sel_schema = pa.schema([(c, pa.string()) for c in ["game_id", "utc_datetime", "time_control", "speed", "result",
                            "termination", "eco", "opening", "event", "movetext"]] +
                           [("white_elo", pa.int16()), ("black_elo", pa.int16())])
    writer = pq.ParquetWriter(out_path, sel_schema, compression="zstd")
    total, scanned, mismatch = 0, 0, 0
    files_used = []
    # spread over the whole month (files are chronological): --spread-files files evenly spaced, equal quota each
    k = max(1, min(args.spread_files, n_files))
    idxs = [round(j * (n_files - 1) / max(k - 1, 1)) for j in range(k)] if k > 1 else [0]
    quota = -(-args.n_games // k)
    for i in idxs:
        file_total0 = total
        url = HF.format(y=args.year, m=args.month, i=i, n=n_files)
        files_used.append(i)
        print(f"[scan] file {i}/{n_files} ({total}/{args.n_games} selected)", flush=True)
        q = f"""select regexp_extract(Site, '[^/]+$') game_id,
                  cast(UTCDate as varchar) || ' ' || substr(cast(UTCTime as varchar), 1, 8) utc_datetime,
                  TimeControl time_control, Result result, Termination termination, ECO eco, Opening opening,
                  regexp_replace(Event, ' https.*', '') event, WhiteElo white_elo, BlackElo black_elo,
                  (movetext like '%[%eval%') has_eval, (movetext like '%[%clk%') has_clk,
                  case when movetext like '%[%eval%' and movetext like '%[%clk%' then movetext end movetext
               from read_parquet('{url}') where Event not like 'Casual%' and TimeControl is not null"""
        reader = con.execute(q).to_arrow_reader(50000)
        done = False
        for batch in reader:
            df = batch.to_pandas()
            tcs = {tc: parse_timecontrol(tc) for tc in df["time_control"].unique()}
            sp = {tc: (classify_speed(*v) if v else None) for tc, v in tcs.items()}
            df["speed"] = df["time_control"].map(sp)
            df = df[df["speed"].notna()]
            scanned += len(df)
            for s, g in df.groupby("speed"):
                c = cov.setdefault(s, [0, 0, 0, 0])
                c[0] += len(g); c[1] += int(g.has_eval.sum()); c[2] += int(g.has_clk.sum())
                c[3] += int((g.has_eval & g.has_clk).sum())
            for k in ("blitz", "rapid"):   # sanity: Event label vs TimeControl-derived speed
                mismatch += int(((df.speed == k) & ~df.event.str.contains(k.capitalize(), na=False)).sum())
            keep = df[df.speed.isin(["blitz", "rapid"]) & df.movetext.notna()
                      & df.white_elo.notna() & df.black_elo.notna()]
            room = min(args.n_games - total, quota - (total - file_total0))
            keep = keep.head(room)
            if len(keep):
                keep = keep.drop(columns=["has_eval", "has_clk"])
                keep["white_elo"] = keep.white_elo.astype("int16"); keep["black_elo"] = keep.black_elo.astype("int16")
                writer.write_table(pa.Table.from_pandas(keep[[f.name for f in sel_schema]], schema=sel_schema,
                                                        preserve_index=False))
                total += len(keep)
            if total >= args.n_games or total - file_total0 >= quota:
                done = total >= args.n_games
                break
        reader = None
        if done:
            break
    writer.close()
    stats = {"year": args.year, "month": args.month, "files_scanned": files_used, "games_scanned_all_speeds": scanned,
             "selected_games": total, "speed_event_label_mismatches_blitz_rapid": mismatch,
             "coverage_by_speed": {s: {"games": c[0], "with_eval": c[1], "with_clk": c[2], "with_both": c[3],
                                       "eval_pct": round(100 * c[1] / c[0], 2), "clk_pct": round(100 * c[2] / c[0], 2),
                                       "both_pct": round(100 * c[3] / c[0], 2)} for s, c in sorted(cov.items())}}
    print(json.dumps(stats, indent=1), flush=True)
    return out_path, stats


# ---------------------------------------------------------------- parse
def _work(games):
    res = []
    for g in games:
        r = process_game(g)
        if r is None:
            res.append((g["game_id"], None, None, None, 0)); continue
        rows, ucis, skipped = r
        sample = zlib.crc32(g["game_id"].encode()) % 500 == 0
        meta = {k: g[k] for k in ("result", "termination", "eco", "opening", "event", "white_elo", "black_elo")} if sample else None
        if sample:
            meta["uci_moves"] = " ".join(ucis); meta["movetext"] = g["movetext"]
        res.append((g["game_id"], rows, meta, len(ucis), skipped))
    # merge to a single dict of lists
    cols = {c: [] for c in COLUMNS}
    samples, bad, nplies, nskip = [], 0, 0, 0
    for gid, rows, meta, n, sk in res:
        if rows is None:
            bad += 1; continue
        nplies += n; nskip += sk
        for c in COLUMNS:
            cols[c].extend(rows[c])
        if meta:
            samples.append((rows, meta))
    return cols, samples, bad, nplies, nskip


def _to_table(cols):
    import datetime as dt
    cols = dict(cols)
    cols["utc_datetime"] = [dt.datetime.strptime(x, "%Y-%m-%d %H:%M:%S") for x in cols["utc_datetime"]]
    return pa.Table.from_pydict(cols, schema=SCHEMA)


def games_chunks(sel_path, size):
    pf = pq.ParquetFile(sel_path)
    for b in pf.iter_batches(batch_size=size):
        d = b.to_pydict()
        yield [{"game_id": d["game_id"][i], "utc_datetime": d["utc_datetime"][i], "time_control": d["time_control"][i],
                "white_elo": d["white_elo"][i], "black_elo": d["black_elo"][i], "movetext": d["movetext"][i],
                **{k: d[k][i] for k in ("result", "termination", "eco", "opening", "event")}}
               for i in range(b.num_rows)]


def parse(args, sel_path):
    os.makedirs(args.processed_dir, exist_ok=True)
    out = os.path.join(args.processed_dir, "moves.parquet")
    writer = pq.ParquetWriter(out, SCHEMA, compression="zstd")
    sample_rows, sample_meta = [], []
    stats = {"games_parsed": 0, "games_dropped_unparseable": 0, "plies": 0, "plies_skipped_missing_eval_or_clock": 0, "rows": 0}
    t0 = time.time()

    def consume(res):
        cols, samples, bad, nplies, nskip = res
        if cols["ply"]:
            writer.write_table(_to_table(cols))
        stats["rows"] += len(cols["ply"]); stats["plies"] += nplies; stats["plies_skipped_missing_eval_or_clock"] += nskip
        stats["games_dropped_unparseable"] += bad
        for rows, meta in samples:
            sample_rows.append(rows); sample_meta.append(meta)

    chunks = games_chunks(sel_path, args.chunk_games)
    pending = []
    with Pool(args.workers) as pool:
        for ch in chunks:
            stats["games_parsed"] += len(ch)
            pending.append(pool.apply_async(_work, (ch,)))
            while len(pending) >= args.workers * 2:   # bounded in-flight work -> bounded RAM
                consume(pending.pop(0).get())
                print(f"[parse] {stats['games_parsed']} games, {stats['rows']} rows, {time.time()-t0:.0f}s", flush=True)
        for p in pending:
            consume(p.get())
    writer.close()
    stats["games_parsed"] -= stats["games_dropped_unparseable"]
    # sample file: full games with move rows + game metadata
    parts = []
    for rows, meta in zip(sample_rows, sample_meta):
        t = _to_table(rows)
        n = t.num_rows
        for k in GAME_COLS:
            t = t.append_column(k, pa.array([meta[k]] * n))
        parts.append(t)
    if parts:
        pq.write_table(pa.concat_tables(parts), os.path.join(args.sample_dir, "sample_games.parquet"),
                       compression="zstd", compression_level=19)
    stats["sample_games"] = len(sample_rows)
    stats["parse_seconds"] = round(time.time() - t0)
    return out, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2025); ap.add_argument("--month", type=int, default=9)
    ap.add_argument("--n-files", type=int, default=62, help="parquet files in that month on HF")
    ap.add_argument("--spread-files", type=int, default=6, help="scan this many evenly spaced files of the month (equal quota)")
    ap.add_argument("--n-games", type=int, default=150_000)
    ap.add_argument("--raw-dir", default=os.environ.get("BR_RAW", os.path.join(ROOT, "data", "raw")))
    ap.add_argument("--processed-dir", default=os.environ.get("BR_PROCESSED", os.path.join(ROOT, "data", "processed")))
    ap.add_argument("--sample-dir", default=os.path.join(ROOT, "data", "processed"))
    ap.add_argument("--min-free-gb", type=float, default=20)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--chunk-games", type=int, default=500)
    ap.add_argument("--skip-scan", action="store_true", help="reuse existing selection parquet in raw-dir")
    a = ap.parse_args()
    a.workers = min(a.workers, 2)
    f = free_gb(a.raw_dir)
    if f < a.min_free_gb:
        sys.exit(f"ERROR: only {f:.1f} GB free on the filesystem of {a.raw_dir}; need >= {a.min_free_gb} GB "
                 f"(use --min-free-gb to lower the threshold, or --raw-dir on a bigger disk).")
    os.makedirs(a.sample_dir, exist_ok=True)
    t0 = time.time()
    sel = os.path.join(a.raw_dir, f"selection_{a.year}-{a.month:02d}.parquet")
    sstats = None
    if not a.skip_scan:
        sel, sstats = scan(a)
        os.makedirs(a.processed_dir, exist_ok=True)
        with open(os.path.join(a.processed_dir, "scan_stats.json"), "w") as fh:
            json.dump(sstats, fh, indent=1)
    out, pstats = parse(a, sel)
    pstats["total_seconds"] = round(time.time() - t0)
    json.dump(pstats, open(os.path.join(a.processed_dir, "parse_stats.json"), "w"), indent=1)
    print(json.dumps(pstats, indent=1)); print("moves.parquet:", out, round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
