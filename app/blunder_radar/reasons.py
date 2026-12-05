"""Plain-language reasons built from SHAP values: the ONE mapping from model features to phrases, used by
Key findings (Q3), the Game replay "Positions to revisit" panel and the Risk simulator.

Related features are grouped (e.g. clock_start, log_clock_start and clock_ratio all describe the player's clock), their
SHAP values are summed, and each group is turned into a short phrase from the values at the start of the turn.
Phrases speak to the player about to move ("you")."""
from __future__ import annotations

import math
from typing import Mapping

from .data import fmt_clock

GROUPS: dict[str, list[str]] = {
    "clock": ["clock_start", "log_clock_start", "clock_ratio"],
    "opp_clock": ["opponent_clock", "clock_diff"],
    "rating": ["player_rating"],
    "opponent": ["opponent_rating", "rating_diff"],
    "time_control": ["base_seconds", "increment", "speed"],
    "phase": ["phase"],
    "move_number": ["move_number"],
    "eval": ["eval_start", "win_chance_start"],
    "material_balance": ["material_balance"],
    "total_material": ["total_material"],
    "legal": ["n_legal_moves"],
    "captures": ["n_captures_available"],
    "check": ["in_check"],
    "king": ["king_exposure"],
}
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs}
GROUP_NAMES = {"clock": "your clock", "opp_clock": "the opponent's clock", "rating": "your rating",
               "opponent": "the rating gap", "time_control": "the time control", "phase": "the game phase",
               "move_number": "the move number", "eval": "the engine eval", "material_balance": "the material balance",
               "total_material": "the material on the board", "legal": "the number of legal moves",
               "captures": "the captures available", "check": "being in check", "king": "king exposure"}

# Plain words for a feature group as a "main reason" in a sentence (Key findings Q3)
GROUP_PLAIN = {"clock": "time pressure", "opp_clock": "the opponent's clock", "rating": "the player's rating",
               "opponent": "the rating gap", "time_control": "the time control", "phase": "the game phase",
               "move_number": "how far into the game", "eval": "how the position stood (engine eval)",
               "material_balance": "the material balance", "total_material": "how much material was left",
               "legal": "how many options there were", "captures": "how sharp the position was",
               "check": "being in check", "king": "king safety"}


def group_shap(shap: Mapping[str, float]) -> dict[str, float]:
    """Sum SHAP values per feature group."""
    sums: dict[str, float] = {}
    for f, s in shap.items():
        grp = GROUP_OF.get(f, f)
        sums[grp] = sums.get(grp, 0.0) + _num(s, 0.0)
    return sums


def _num(v, default=float("nan")) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(x) else x


def _secs(s: float) -> str:
    return f"{s:.0f} s" if s < 60 else fmt_clock(s)


def phrase(group: str, v: Mapping) -> str:
    """Plain-language description of one feature group, from the feature values of the turn."""
    g = lambda k: v.get(k) if hasattr(v, "get") else None  # noqa: E731
    if group == "clock":
        c, ratio = _num(g("clock_start")), _num(g("clock_ratio"))
        if c < 60:   # only phrased as time pressure under a minute
            return f"only {c:.0f} s left on your clock"
        if not math.isnan(ratio):
            return f"{ratio:.0%} of the base time left"
        return f"{_secs(c)} on the clock"
    if group == "opp_clock":
        d = _num(g("clock_diff"), 0.0)
        if d <= -5:
            return f"{_secs(-d)} behind the opponent on the clock"
        if d >= 5:
            return f"{_secs(d)} ahead of the opponent on the clock"
        return "level on the clock"
    if group == "rating":
        r = _num(g("player_rating"))
        return f"{r:.0f}-rated player" + (" (lower ratings blunder more)" if r < 1500 else "")
    if group == "opponent":
        d = _num(g("rating_diff"), 0.0)
        if d <= -50:
            return f"facing a stronger opponent ({-d:.0f} Elo higher)"
        if d >= 50:
            return f"facing a weaker opponent ({d:.0f} Elo lower)"
        return "evenly matched opponent"
    if group == "time_control":
        base, inc, speed = _num(g("base_seconds")), _num(g("increment"), 0.0), str(g("speed") or "")
        tc = f"{base / 60:g}+{inc:.0f}" if not math.isnan(base) else ""
        return f"{tc} {speed}".strip() + (" with no increment" if inc == 0 else "")
    if group == "phase":
        p = str(g("phase") or "")
        return {"middlegame": "middlegame, the danger zone", "opening": "still in the opening",
                "endgame": "endgame"}.get(p, p)
    if group == "move_number":
        n = _num(g("move_number"))
        if n <= 10:
            return f"early in the game (move {n:.0f})"
        return f"late in the game (move {n:.0f})" if n >= 20 else f"move {n:.0f}"
    if group == "eval":
        e = _num(g("eval_start"), 0.0)
        if e >= 1.5:
            return f"you were clearly better ({e:+.1f}), so more to lose"
        if e >= 0.5:
            return f"you were better ({e:+.1f}), so more to lose"
        if e > -0.5:
            return f"balanced position ({e:+.1f})"
        if e > -1.5:
            return f"you were worse ({e:+.1f})"
        return f"you were losing ({e:+.1f})"
    if group == "material_balance":
        m = _num(g("material_balance"), 0.0)
        if m == 0:
            return "material level"
        k = abs(m)
        return f"{'up' if m > 0 else 'down'} {k:.0f} pawn{'s' if k != 1 else ''} in material"
    if group == "total_material":
        m = _num(g("total_material"))
        if m >= 60:
            return f"many pieces still on the board ({m:.0f} points)"
        if m <= 25:
            return f"few pieces left ({m:.0f} points)"
        return f"{m:.0f} points of material on the board"
    if group == "legal":
        n = _num(g("n_legal_moves"))
        if n >= 35:
            return f"many options ({n:.0f} legal moves)"
        if n <= 12:
            return f"few legal moves ({n:.0f})"
        return f"{n:.0f} legal moves"
    if group == "captures":
        n = _num(g("n_captures_available"), 0.0)
        if n >= 3:
            return f"sharp position with {n:.0f} captures available"
        if n >= 1:
            return f"{n:.0f} capture{'s' if n > 1 else ''} available"
        return "no captures available"
    if group == "check":
        return "you are in check" if bool(g("in_check")) else "not in check"
    if group == "king":
        k = _num(g("king_exposure"), 0.0)
        return f"exposed king ({k:.0f} attacked squares around it)" if k >= 2 else f"king exposure {k:.0f}"
    return group.replace("_", " ")


def top_reasons(shap: Mapping[str, float], values: Mapping, n: int = 3) -> list[tuple[str, float]]:
    """Top-n feature groups that RAISE the risk (positive summed SHAP), as (phrase, shap log-odds).
    If fewer than n groups raise it, only those are returned."""
    sums = group_shap(shap)
    ranked = sorted(((s, grp) for grp, s in sums.items() if s > 0), reverse=True)[:n]
    return [(phrase(grp, values), s) for s, grp in ranked]


def reasons_from_row(row, n: int = 3) -> list[tuple[str, float]]:
    """From an Explanation.row() table (columns feature, shap, value)."""
    shap = dict(zip(row.feature, row.shap))
    values = dict(zip(row.feature, row.value))
    return top_reasons(shap, values, n)


def sentence(reasons: list[tuple[str, float]]) -> str:
    if not reasons:
        return "nothing in this position pushes the risk above the model baseline"
    return ", ".join(p for p, _ in reasons)
