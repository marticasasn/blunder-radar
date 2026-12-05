"""Board, eval bar, clocks and move list as HTML snippets."""
from __future__ import annotations

import html

import chess
import chess.svg
import pandas as pd

from . import theme as T
from .data import fmt_clock

BOARD_COLORS = {
    "square light": T.BOARD_LIGHT,
    "square dark": T.BOARD_DARK,
    "square light lastmove": "#F6F669",
    "square dark lastmove": "#BACA2B",
    "margin": T.PANEL,
    "coord": T.MUTED,
    "inner border": T.PANEL,
    "outer border": T.PANEL,
}


def board_svg(board: chess.Board, lastmove: chess.Move | None, next_move: chess.Move | None, blunder: bool,
              flipped: bool = False, size: int = 520) -> str:
    arrows = []
    if next_move is not None:
        colour = T.DANGER + "D0" if blunder else T.WARNING + "B0"
        arrows.append(chess.svg.Arrow(next_move.from_square, next_move.to_square, color=colour))
    check = board.king(board.turn) if board.is_check() else None
    return chess.svg.board(board, orientation=chess.BLACK if flipped else chess.WHITE, lastmove=lastmove,
                           arrows=arrows, check=check, size=size, colors=BOARD_COLORS, coordinates=True)


def lichess_url(board: chess.Board) -> str:
    """Lichess analysis board for this position (no engine in the app), seen from the side to move."""
    side = "white" if board.turn == chess.WHITE else "black"
    return f"https://lichess.org/analysis/{board.fen().replace(' ', '_')}?color={side}"


def lichess_link(board: chess.Board, text: str = "Analyse on Lichess ↗") -> str:
    return (f'<a class="br-lichess" href="{lichess_url(board)}" target="_blank" rel="noopener" '
            f'title="Open this position on the Lichess analysis board (new tab)">{text}</a>')


def eval_bar(white_win_chance: float, eval_white: float, flipped: bool = False) -> str:
    pct = max(2.0, min(98.0, white_win_chance * 100))
    txt = f"{abs(eval_white):.1f}" if abs(eval_white) < 9.95 else "10+"
    white_on_top = flipped
    # white portion grows from the bottom (or from the top when flipped)
    style = f"height:{pct:.1f}%;" + ("margin-top:0;margin-bottom:auto;" if white_on_top else "")
    lbl_pos = "bottom:4px;" if (eval_white >= 0) != white_on_top else "top:4px;"
    lbl_col = "#312E2B" if eval_white >= 0 else "#FFFFFF"
    return (f'<div class="br-evalbar" title="Engine eval (White view): {eval_white:+.2f}">'
            f'<div class="white" style="{style}"></div>'
            f'<div class="lbl" style="{lbl_pos}color:{lbl_col}">{txt}</div></div>')


def board_with_bar(svg: str, bar: str) -> str:
    return f'<div class="br-board">{bar}<div style="flex:1">{svg}</div></div>'


def player_strip(colour: str, elo: int, clock: float | None, to_move: bool, blunders: int) -> str:
    avatar = "♔" if colour == "white" else "♚"
    cls = "w" if colour == "white" else "b"
    clock_cls = "br-clock"
    if to_move:
        clock_cls += " active"
    if clock is not None and clock < 20:
        clock_cls += " low"
    bl = T.pill(f"{blunders} blunder{'s' if blunders != 1 else ''}", "danger" if blunders else "green")
    return (f'<div class="br-player"><div class="who"><div class="avatar {cls}">{avatar}</div>{colour.title()}'
            f'<span class="elo">({elo})</span>{bl}</div><div class="{clock_cls}">{fmt_clock(clock)}</div></div>')


def move_list(sans: list[str], risk_by_ply: dict[int, float], blunder_plies: set[int], current_ply: int) -> str:
    rows = []
    for i in range(0, len(sans), 2):
        cells = [f'<td class="num">{i // 2 + 1}.</td>']
        for ply in (i + 1, i + 2):
            if ply > len(sans):
                cells.append("<td></td>")
                continue
            san = html.escape(sans[ply - 1])
            r = risk_by_ply.get(ply)
            if r is None:
                dot = '<span class="dot" style="background:#5A5754" title="not analysed"></span>'
                body = f'<span class="na">{san}</span>'
            else:
                _, col = T.risk_band(r)
                dot = f'<span class="dot" style="background:{col}" title="risk {T.fmt_risk(r)}"></span>'
                body = f'<span class="bl">{san}??</span>' if ply in blunder_plies else san
            cls = "mv cur" if ply == current_ply else "mv"
            anchor = ' id="br-cur"' if ply == current_ply else ""
            cells.append(f'<td class="{cls}"{anchor}>{dot}{body}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="br-moves"><table>{"".join(rows)}</table></div>'


def actual_chip(actual_blunder: int, drop: float, move: str | None = None) -> str:
    """What the move played actually did to the mover's win chance, in points with one decimal."""
    change = -float(drop) * 100
    if abs(change) < 0.05:
        change = 0.0
    who = html.escape(move) if move else "the move"
    txt = (f"lost {-change:.1f} pts" if change < 0 else f"gained {change:.1f} pts" if change > 0
           else "kept the win chance")
    if actual_blunder:
        return T.pill(f"What happened: {who} {txt}, BLUNDER", "danger")
    return T.pill(f"What happened: {who} {txt}, no blunder", "warn" if change <= -10 else "green")


def risk_card(risk: float, base_rate: float, actual_blunder: int | None, drop: float | None,
              move: str | None = None) -> str:
    label, colour = T.risk_band(risk)
    ratio = risk / base_rate if base_rate else float("nan")
    width = min(100.0, risk / 0.25 * 100)
    outcome = actual_chip(actual_blunder, drop, move) if actual_blunder is not None and drop is not None else ""
    return (f'<div class="br-risk compact"><div class="br-small">Risk that the next move is a blunder (before moving)</div>'
            f'<div style="display:flex;align-items:baseline;gap:.8rem;flex-wrap:wrap">'
            f'<div class="big" style="color:{colour}">{T.fmt_risk(risk)}</div>'
            f'<div class="band" style="color:{colour}">{label} risk · {T.fmt_mult(ratio)} the average move ({base_rate:.1%})</div></div>'
            f'<div class="br-meter"><div style="width:{width:.1f}%;background:{colour}"></div></div>'
            f'<div>{outcome}</div></div>')


def game_header(g: pd.Series) -> str:
    res = {"1-0": "White won", "0-1": "Black won", "1/2-1/2": "Draw"}.get(g.result, g.result)
    term = "on time" if g.termination == "Time forfeit" else ""
    date = pd.Timestamp(g.utc_datetime).strftime("%d %b %Y")
    pills = "".join([T.pill(f"{g.speed.title()} {g.time_control}", "green"), T.pill(f"{res} {term}".strip()),
                     T.pill(f"{g.eco} · {html.escape(str(g.opening))}"), T.pill(f"{g.n_plies // 2 + g.n_plies % 2} moves"),
                     T.pill(f"{g.n_blunders} blunders", "danger" if g.n_blunders else "")])
    link = f'<a href="https://lichess.org/{g.game_id}" target="_blank" style="color:{T.GREEN_HOVER}">Lichess ↗</a>'
    return (f'<div class="br-gamebar"><div><span class="t">White {g.white_elo} vs Black {g.black_elo}</span>{pills}</div>'
            f'<span class="br-small">{date} · {html.escape(str(g.event))} · {link}</span></div>')
