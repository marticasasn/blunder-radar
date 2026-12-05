"""Page 2 - Risk simulator: set the situation at the start of a turn, read the risk and its SHAP explanation."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from blunder_radar import charts as C
from blunder_radar import reasons as R
from blunder_radar import theme as T
from blunder_radar.data import fmt_clock, load_games
from blunder_radar.model import average_risk, explain, load_model, predict

TIME_CONTROLS = {"blitz": ["3+0", "3+2", "5+0", "5+3"], "rapid": ["10+0", "10+5", "15+10"]}
PHASE_MATERIAL = {"opening": 76, "middlegame": 58, "endgame": 26}

DEFAULTS = dict(sim_rating=1600, sim_diff=0, sim_clock=120, sim_speed="Blitz", sim_tc="3+2", sim_phase="Middlegame",
                sim_balance=0, sim_material=58, sim_eval=0.3, sim_legal=32, sim_caps=2, sim_check=False, sim_king=1,
                sim_move=24)
PRESETS = {
    "Time scramble": dict(sim_clock=8, sim_phase="Middlegame", sim_eval=1.5, sim_legal=38, sim_caps=3, sim_king=2,
                          sim_move=38, sim_material=50),
    "Quiet opening": dict(sim_clock=170, sim_phase="Opening", sim_eval=0.2, sim_legal=28, sim_caps=0, sim_king=0,
                          sim_move=6, sim_material=78, sim_balance=0),
    "Lost cause": dict(sim_clock=60, sim_phase="Endgame", sim_eval=-7.0, sim_legal=18, sim_caps=1, sim_king=1,
                       sim_move=45, sim_material=22, sim_balance=-9),
    "Reset": DEFAULTS,
}
CLOCK_STEPS = [1, 2, 3, 5, 8, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300, 420, 600, 900]


def _apply(preset):
    for k, v in PRESETS[preset].items():
        st.session_state[k] = v


def _tc_seconds(tc: str):
    b, i = tc.split("+")
    return int(b) * 60, int(i)


def _features(s) -> dict:
    base, inc = _tc_seconds(s["sim_tc"])
    return {
        "player_rating": s["sim_rating"], "opponent_rating": s["sim_rating"] - s["sim_diff"], "rating_diff": s["sim_diff"],
        "clock_start": float(s["sim_clock"]), "opponent_clock": float(s["sim_clock"]),
        "clock_ratio": float(s["sim_clock"]) / base, "clock_diff": 0.0, "base_seconds": base, "increment": inc,
        "speed": s["sim_speed"].lower(), "phase": s["sim_phase"].lower(), "move_number": s["sim_move"],
        "total_material": s["sim_material"], "material_balance": s["sim_balance"], "eval_start": s["sim_eval"],
        "win_chance_start": 1 / (1 + np.exp(-0.368208 * s["sim_eval"])), "n_legal_moves": s["sim_legal"],
        "n_captures_available": s["sim_caps"], "in_check": s["sim_check"], "king_exposure": s["sim_king"],
    }


def _sensitivity(feat: dict, key: str, grid, label: str, fmt: str, current) -> go.Figure:
    rows = pd.DataFrame([{**feat, key: v} for v in grid])
    if key == "clock_start":
        rows["clock_ratio"] = rows["clock_start"] / feat["base_seconds"]
        rows["opponent_clock"] = rows["clock_start"]
    if key == "eval_start":
        rows["win_chance_start"] = 1 / (1 + np.exp(-0.368208 * rows["eval_start"]))
    if key == "player_rating":
        rows["opponent_rating"] = rows["player_rating"] - feat["rating_diff"]
    p = predict(rows)
    cur = float(predict(feat)[0])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(grid), y=p, mode="lines", line=dict(color=T.GREEN, width=2.5, shape="spline"),
                             fill="tozeroy", fillcolor="rgba(129,182,76,.10)",
                             customdata=[T.fmt_risk(v) for v in p],
                             hovertemplate=f"{label} %{{x:{fmt}}}<br>risk %{{customdata}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[current], y=[cur], mode="markers", marker=dict(size=12, color=T.risk_band(cur)[1],
                             line=dict(color=T.TEXT, width=2)), hoverinfo="skip"))
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    if key == "clock_start":
        ticks = [1, 3, 10, 30, 60, 120, 300, 600]
        fig.update_xaxes(type="log", tickvals=ticks, ticktext=[f"{t}s" if t < 60 else f"{t // 60}m" for t in ticks])
    fig.update_xaxes(title_text=label)
    fig.update_layout(height=230, showlegend=False, margin=dict(l=8, r=8, t=12, b=8))
    return fig


REF_CLOCK = 120   # the "what if" reference: the same position with 2 minutes on the clock


def _clock_words(sec: int) -> str:
    return f"{sec} s" if sec < 60 else (f"{sec // 60} min" if sec % 60 == 0 else fmt_clock(sec))


def _change(old: float, new: float) -> str:
    """'goes from A to B (×N)', robust to risks below 0.1% (never ×0.0 or ×nan)."""
    if old < 0.001 and new < 0.001:
        return "stays <b>below 0.1%</b>"
    m = "×<0.1" if new / old < 0.1 else ("×>100" if old < 0.001 or new / old > 100 else f"×{new / old:.1f}")
    return f"goes from <b>{T.fmt_risk(old)}</b> to <b>{T.fmt_risk(new)}</b> ({m})"


def _what_if(s: dict, risk: float) -> str:
    """Compare the current setting with the same position at 2 minutes on the clock (both clocks, as in the inputs)."""
    clock = int(s["sim_clock"])
    if clock == REF_CLOCK:   # at the reference itself, show the time-scramble version instead
        alt = float(predict(_features({**s, "sim_clock": 10}))[0])
        return f"<b>What if:</b> with 10 s instead of 2 min your risk {_change(risk, alt)}."
    ref = float(predict(_features({**s, "sim_clock": REF_CLOCK}))[0])
    return f"<b>What if:</b> with {_clock_words(clock)} instead of 2 min your risk {_change(ref, risk)}."


def render():
    moves, _ = load_games()
    model = load_model()
    base_rate = average_risk()   # mean predicted risk over the bundled moves = the "average move"
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)

    T.hero("Risk simulator", "Build a situation at the start of a turn and see how the radar reacts. Every input is known before the "
           "move is played: rating, clock, time control, phase, material and the engine evaluation of the position. "
           "It is a post-game review tool: the player does not see the engine eval during the game.")
    live = getattr(model, "fallback", model)   # the simulator needs a live model (stored scores only cover the sample)
    if getattr(live, "is_mock", False):
        st.markdown('<div class="br-banner"><b>Preview model.</b> The simulator uses the placeholder additive model. '
                    'Shapes follow the EDA findings, but the numbers are not the trained model yet.</div>', unsafe_allow_html=True)

    pc = st.columns(len(PRESETS))
    for col, name in zip(pc, PRESETS):
        col.button(name, on_click=_apply, args=(name,), width="stretch", type="secondary" if name == "Reset" else "primary")

    left, right = st.columns([5, 7], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### The player")
            st.slider("Rating", 600, 2800, step=25, key="sim_rating")
            st.slider("Rating difference (player − opponent)", -600, 600, step=10, key="sim_diff")
            st.markdown("#### The clock")
            sp = st.segmented_control("Speed", ["Blitz", "Rapid"], key="sim_speed")
            sp = (sp or "Blitz").lower()
            if st.session_state.get("sim_tc") not in TIME_CONTROLS[sp]:
                st.session_state.sim_tc = TIME_CONTROLS[sp][1 if sp == "blitz" else 0]
            st.segmented_control("Time control", TIME_CONTROLS[sp], key="sim_tc")
            st.select_slider("Clock left (seconds)", CLOCK_STEPS + sorted({st.session_state.sim_clock} - set(CLOCK_STEPS)),
                             key="sim_clock", format_func=lambda s: f"{s}s" if s < 60 else f"{s // 60}:{s % 60:02d}")
            st.markdown("#### The position")
            st.segmented_control("Game phase", ["Opening", "Middlegame", "Endgame"], key="sim_phase")
            st.slider("Engine eval (pawns, player's view)", -10.0, 10.0, step=0.1, key="sim_eval")
            st.slider("Material balance (player's view)", -15, 15, key="sim_balance")
            st.slider("Material on board (pawn = 1, start = 78)", 4, 78, key="sim_material",
                      help=f"Typical values: opening {PHASE_MATERIAL['opening']}, middlegame {PHASE_MATERIAL['middlegame']}, endgame {PHASE_MATERIAL['endgame']}")
            with st.expander("Sharpness of the position"):
                st.slider("Legal moves", 1, 70, key="sim_legal")
                st.slider("Captures available", 0, 12, key="sim_caps")
                st.slider("King exposure (attacked squares around the king)", 0, 9, key="sim_king")
                st.slider("Move number", 1, 100, key="sim_move")
                st.toggle("In check", key="sim_check")

    s = dict(st.session_state)
    s["sim_speed"] = s.get("sim_speed") or "Blitz"
    s["sim_phase"] = s.get("sim_phase") or "Middlegame"
    s["sim_tc"] = s.get("sim_tc") or TIME_CONTROLS[s["sim_speed"].lower()][0]
    feat = _features(s)
    risk = float(predict(feat)[0])
    ex = explain(feat)

    with right:
        st.markdown(f'<div class="br-whatif">{_what_if(s, risk)}<br><span class="br-small">Main reasons: '
                    f'{R.sentence(R.reasons_from_row(ex.row(0)))}</span></div>', unsafe_allow_html=True)
        st.caption("Only the clock changes here; everything else stays fixed. In the raw data, low-clock moves also tend "
                   "to come in later, sharper positions, so the observed gap (Key findings, Q1) is larger.")
        g1, g2 = st.columns([3, 2])
        with g1:
            st.plotly_chart(C.risk_gauge(risk, base_rate), width="stretch", config=T.PLOTLY_CONFIG)
        with g2:
            label, colour = T.risk_band(risk)
            odds = risk / base_rate
            st.markdown(
                T.kpi("Compared with an average move", T.fmt_mult(odds), f"average predicted risk over the sample moves: {base_rate:.1%}")
                + "<div style='height:.7rem'></div>"
                + T.kpi("Expected blunders", f"{risk * 40:.1f}", "if every one of 40 moves looked like this one")
                + "<div style='height:.7rem'></div>"
                + T.kpi("Band", f"<span style='color:{colour}'>{label}</span>", "Low < 3% · Moderate < 6% · High < 12%"),
                unsafe_allow_html=True)
        st.plotly_chart(C.shap_waterfall(ex.row(0), ex.base_value, title="What drives this risk (SHAP)", calibrated=risk),
                        width="stretch", config=T.PLOTLY_CONFIG)
        st.caption("SHAP contributions are in log-odds of the raw model; the gauge shows the calibrated probability. "
                   "The dashed line is the model baseline (mean log-odds), which is lower than the average predicted risk.")

        st.markdown("#### What if...")
        t1, t2, t3 = st.tabs(["...the clock changes", "...the eval changes", "...the rating changes"])
        with t1:
            st.plotly_chart(_sensitivity(feat, "clock_start", np.geomspace(1, 900, 60), "Clock left (s, log scale)", ".0f",
                                         feat["clock_start"]), width="stretch", config=T.PLOTLY_CONFIG)
        with t2:
            st.plotly_chart(_sensitivity(feat, "eval_start", np.linspace(-10, 10, 81), "Engine eval (pawns)", "+.1f",
                                         feat["eval_start"]), width="stretch", config=T.PLOTLY_CONFIG)
        with t3:
            st.plotly_chart(_sensitivity(feat, "player_rating", np.arange(600, 2801, 50), "Rating", ".0f",
                                         feat["player_rating"]), width="stretch", config=T.PLOTLY_CONFIG)
        st.caption("Everything else stays as set on the left. The dot marks the current situation.")
