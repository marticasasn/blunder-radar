"""Pure helpers: TimeControl parsing, speed classification, win chance, blunder label."""
import math
import re

WIN_CHANCE_K = 0.00368208   # Lichess win-probability slope
CP_CAP = 1000               # evals (and mates) are clipped to +-1000 cp (Lichess convention)
BLUNDER_DROP = 0.20         # blunder = mover's win chance drops by >= 0.20

_TC = re.compile(r"^(\d+)\+(\d+)$")


def parse_timecontrol(tc):
    """'180+2' -> (180, 2). Returns None for '-', '?' (correspondence) or malformed values."""
    if tc is None:
        return None
    m = _TC.match(tc.strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def classify_speed(base, inc):
    """Lichess rule: estimated duration = base + 40*inc seconds.
    <30 ultrabullet, <180 bullet, <480 blitz, <1500 rapid, else classical
    (Lichess Speed ranges: 0-29, 30-179, 180-479, 480-1499, 1500+)."""
    t = base + 40 * inc
    if t < 30:
        return "ultrabullet"
    if t < 180:
        return "bullet"
    if t < 480:
        return "blitz"
    if t < 1500:
        return "rapid"
    return "classical"


def cap_cp(cp):
    return max(-CP_CAP, min(CP_CAP, cp))


def win_chance(cp):
    """Win probability of the side whose centipawn eval is `cp` (Lichess formula)."""
    return 1.0 / (1.0 + math.exp(-WIN_CHANCE_K * cap_cp(cp)))


def is_blunder(drop):
    return 1 if drop >= BLUNDER_DROP - 1e-12 else 0
