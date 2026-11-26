"""Move-level feature extraction for one game (python-chess). Features use only start-of-turn info."""
import re
import chess
from common import CP_CAP, win_chance, cap_cp, is_blunder, parse_timecontrol, classify_speed

_MOVE = re.compile(r"\d+\.+\s*(\S+)\s*(\{[^}]*\})?")
_EVAL = re.compile(r"\[%eval ([^\]]+)\]")
_CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
ENDGAME_NPM = 26     # non-pawn material (both sides) <= 26 -> endgame
OPENING_MAX_MOVE = 10

COLUMNS = ["game_id", "utc_datetime", "ply", "side", "speed", "base_seconds", "increment",
           "player_rating", "opponent_rating", "rating_diff", "clock_start", "opponent_clock",
           "clock_ratio", "clock_diff", "move_number", "phase", "material_balance", "total_material",
           "n_legal_moves", "in_check", "n_captures_available", "king_exposure",
           "eval_start", "win_chance_start", "played_uci",
           "target_eval_after", "target_win_chance_after", "target_drop", "target_blunder"]


def eval_cp(s):
    """Eval string (pawns from White's view, or '#N' mate) -> capped centipawns."""
    s = s.strip()
    if s.startswith("#"):
        return -CP_CAP if s.startswith("#-") else CP_CAP    # mate -> +-1000 cp
    return cap_cp(int(round(float(s) * 100)))


def parse_movetext(movetext):
    """-> list of (san, cp_white or None, clock_seconds or None)."""
    out = []
    for m in _MOVE.finditer(movetext):
        san = m.group(1).rstrip("!?")
        com = m.group(2) or ""
        e = _EVAL.search(com)
        c = _CLK.search(com)
        cp = None
        if e:
            try:
                cp = eval_cp(e.group(1))
            except ValueError:
                cp = None
        clk = int(c.group(1)) * 3600 + int(c.group(2)) * 60 + float(c.group(3)) if c else None
        out.append((san, cp, clk))
    return out


def _material(board, color):
    return sum(VAL[p.piece_type] for p in board.piece_map().values() if p.color == color and p.piece_type in VAL)


def _npm(board, color):
    return sum(VAL[p.piece_type] for p in board.piece_map().values()
               if p.color == color and p.piece_type in VAL and p.piece_type != chess.PAWN)


def _king_exposure(board, color):
    """Number of squares in the 3x3 zone around the mover's king attacked by the opponent."""
    ks = board.king(color)
    if ks is None:
        return 0
    zone = [ks] + list(board.attacks(ks))
    return sum(1 for sq in zone if board.is_attacked_by(not color, sq))


def process_game(g):
    """g: dict with game_id, utc_datetime, white_elo, black_elo, time_control, movetext.
    Returns (rows dict of lists, uci list, n_skipped_moves) or None if unparseable."""
    tc = parse_timecontrol(g["time_control"])
    if tc is None:
        return None
    base, inc = tc
    speed = classify_speed(base, inc)
    moves = parse_movetext(g["movetext"])
    board = chess.Board()
    rows = {c: [] for c in COLUMNS}
    ucis, skipped = [], 0
    n = len(moves)
    for i, (san, cp_after, clk_after) in enumerate(moves):
        white = (i % 2 == 0)
        color = chess.WHITE if white else chess.BLACK
        try:
            mv = board.parse_san(san)
        except ValueError:
            return None   # corrupt game: drop entirely
        cp_before = 0 if i == 0 else moves[i - 1][1]      # ply 1: start position = 0 cp
        clock_start = base if i < 2 else moves[i - 2][2]
        opp_clock = base if i == 0 else moves[i - 1][2]
        ok = (cp_before is not None and cp_after is not None and clock_start is not None and opp_clock is not None)
        if ok:
            sgn = 1 if white else -1
            ev0, ev1 = sgn * cp_before, sgn * cp_after
            p0, p1 = win_chance(ev0), win_chance(ev1)
            drop = p0 - p1
            pr, orr = (g["white_elo"], g["black_elo"]) if white else (g["black_elo"], g["white_elo"])
            mat_me, mat_opp = _material(board, color), _material(board, not color)
            npm = _npm(board, True) + _npm(board, False)
            mnum = i // 2 + 1
            phase = "endgame" if npm <= ENDGAME_NPM else ("opening" if mnum <= OPENING_MAX_MOVE else "middlegame")
            r = rows
            r["game_id"].append(g["game_id"]); r["utc_datetime"].append(g["utc_datetime"])
            r["ply"].append(i + 1); r["side"].append("white" if white else "black")
            r["speed"].append(speed); r["base_seconds"].append(base); r["increment"].append(inc)
            r["player_rating"].append(pr); r["opponent_rating"].append(orr); r["rating_diff"].append(pr - orr)
            r["clock_start"].append(clock_start); r["opponent_clock"].append(opp_clock)
            r["clock_ratio"].append(clock_start / base if base else None)
            r["clock_diff"].append(clock_start - opp_clock)
            r["move_number"].append(mnum); r["phase"].append(phase)
            r["material_balance"].append(mat_me - mat_opp); r["total_material"].append(mat_me + mat_opp)
            r["n_legal_moves"].append(board.legal_moves.count()); r["in_check"].append(board.is_check())
            r["n_captures_available"].append(sum(1 for m in board.legal_moves if board.is_capture(m)))
            r["king_exposure"].append(_king_exposure(board, color))
            r["eval_start"].append(ev0 / 100.0); r["win_chance_start"].append(p0)
            r["played_uci"].append(mv.uci())
            r["target_eval_after"].append(ev1 / 100.0); r["target_win_chance_after"].append(p1)
            r["target_drop"].append(drop); r["target_blunder"].append(is_blunder(drop))
        else:
            skipped += 1
        ucis.append(mv.uci())
        board.push(mv)
    return rows, ucis, skipped
