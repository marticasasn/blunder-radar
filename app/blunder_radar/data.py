"""Loading the bundled sample games (data/processed/sample_games.parquet)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_GAMES = ROOT / "data" / "processed" / "sample_games.parquet"
SAMPLE_SCORED = ROOT / "data" / "processed" / "sample_games_scored.parquet"
BASELINE_METRICS = ROOT / "reports" / "baseline_metrics.json"
REPORTS = ROOT / "reports"

GAME_COLS = ["game_id", "utc_datetime", "speed", "base_seconds", "increment", "white_elo", "black_elo", "result",
             "termination", "eco", "opening", "event", "uci_moves"]


@st.cache_data(show_spinner="Loading games...")
def load_games() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (moves, games).

    moves: one row per analysed ply (all columns of sample_games.parquet except the long game-level strings).
    games: one row per game with players' ratings, speed, result, opening and summary stats.
    """
    df = pd.read_parquet(SAMPLE_GAMES)
    df = df.sort_values(["game_id", "ply"]).reset_index(drop=True)
    games = df.groupby("game_id", sort=False)[GAME_COLS[1:]].first().reset_index()
    tmp = df.assign(wb=df["target_blunder"] * (df["side"] == "white"), bb=df["target_blunder"] * (df["side"] == "black"))
    stats = tmp.groupby("game_id").agg(n_moves_analysed=("ply", "size"), n_blunders=("target_blunder", "sum"),
                                       white_blunders=("wb", "sum"), black_blunders=("bb", "sum"))
    games = games.merge(stats, on="game_id")
    games["n_plies"] = games["uci_moves"].str.split().str.len()
    games["time_control"] = games["base_seconds"].map(lambda b: f"{b // 60}" if b % 60 == 0 else f"{b / 60:g}") + "+" + games["increment"].astype(str)
    games = games.sort_values(["utc_datetime"]).reset_index(drop=True)
    moves = df.drop(columns=["uci_moves", "movetext"])
    return moves, games


@st.cache_data(show_spinner=False)
def pick_demo_game() -> str:
    """Curated demo: blitz, both players 1400-1900, 3-6 blunders, at least one blunder with < 30 s on the clock.
    Among the candidates, prefer more time-pressure blunders, then a game length close to 60 plies."""
    moves, games = load_games()
    tp = (moves[(moves.target_blunder == 1) & (moves.clock_start < 30)].groupby("game_id").size()
          .rename("tp_blunders"))
    g = games.merge(tp, on="game_id", how="left").fillna({"tp_blunders": 0})
    cand = g[(g.speed == "blitz") & g.white_elo.between(1400, 1900) & g.black_elo.between(1400, 1900)
             & g.n_blunders.between(3, 6) & (g.tp_blunders >= 1)]
    if cand.empty:  # fallback: the game with most blunders
        return str(games.sort_values("n_blunders", ascending=False).game_id.iloc[0])
    cand = cand.assign(len_gap=(cand.n_plies - 60).abs()).sort_values(["tp_blunders", "len_gap", "game_id"],
                                                                     ascending=[False, True, True])
    return str(cand.game_id.iloc[0])


def game_label(g: pd.Series) -> str:
    res = {"1-0": "1-0", "0-1": "0-1", "1/2-1/2": "½-½"}.get(g.result, g.result)
    bl = f" · {g.n_blunders} blunder{'s' if g.n_blunders != 1 else ''}"
    return f"{g.speed.title()} {g.time_control} · {g.white_elo} vs {g.black_elo} · {res}{bl} · {g.opening}"


@dataclass
class Replay:
    """Positions and SAN of a full game, built from its UCI moves."""
    sans: list[str]
    boards: list[chess.Board]         # boards[i] = position before ply i+1 (boards[0] = start position)
    moves: list[chess.Move]


@st.cache_data(show_spinner=False, max_entries=64)
def replay_game(uci_moves: str) -> Replay:
    board = chess.Board()
    sans, boards, moves = [], [board.copy(stack=False)], []
    for u in uci_moves.split():
        mv = chess.Move.from_uci(u)
        sans.append(board.san(mv))
        board.push(mv)
        moves.append(mv)
        boards.append(board.copy(stack=False))
    return Replay(sans, boards, moves)


def fmt_clock(seconds: float) -> str:
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return "–"
    s = max(0.0, float(seconds))
    if s < 20:
        return f"{int(s // 60)}:{s % 60:04.1f}"
    s = int(round(s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def eval_to_win_chance(pawns: float) -> float:
    """Lichess formula with eval in pawns (the parquet stores evals in pawns, capped at +-10)."""
    return 1.0 / (1.0 + math.exp(-0.368208 * pawns))


def load_baseline_metrics() -> dict | None:
    if BASELINE_METRICS.exists():
        try:
            return json.loads(BASELINE_METRICS.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    return None


def overall_blunder_rate(moves: pd.DataFrame) -> float:
    return float(np.mean(moves["target_blunder"]))
