"""Landing page - Key findings: the three business questions, answered from the project's result files."""
import json

import pandas as pd
import streamlit as st

from blunder_radar import board as B
from blunder_radar import charts as C
from blunder_radar import reasons as R
from blunder_radar import theme as T
from blunder_radar.data import REPORTS, ROOT, fmt_clock, load_games, pick_demo_game, replay_game
from blunder_radar.model import average_risk, explain, global_importance, score_sample
from views.nav import DEMO, open_in_replay

TABLEAU = ROOT / "tableau"
MIN_CELL = 2000   # clock x phase cells with fewer moves are hidden, as in the report (Figure 2)
SUBSETS = {"All positions": "all", "Balanced (win chance 20-80%)": "balanced_0.2_0.8"}


@st.cache_data(show_spinner=False)
def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLEAU / name)


@st.cache_data(show_spinner=False)
def _metrics() -> dict:
    return json.loads((REPORTS / "model_metrics.json").read_text(encoding="utf-8"))


def _question(n: int, q: str, answer: str):
    st.markdown(f'<div class="br-q"><span class="n">Q{n}</span><div><div class="q">{q}</div>'
                f'<div class="a">{answer}</div></div></div>', unsafe_allow_html=True)


def _kpis(items):
    """One row of KPI tiles as a single CSS grid, so all tiles in the row get the same height."""
    tiles = "".join(T.kpi(label, value, sub) for label, value, sub in items)
    st.markdown(f'<div class="br-kpirow" style="--n:{len(items)}">{tiles}</div>', unsafe_allow_html=True)


def _pooled(d: pd.DataFrame) -> float:
    return float(d.blunders.sum() / d["count"].sum())


def _q1():
    cp, rb, ph, ce = (_csv("clock_by_phase.csv"), _csv("by_rating_band.csv"), _csv("by_phase.csv"),
                      _csv("clock_effect_by_phase.csv"))
    mid = ce[ce.phase == "middlegame"].set_index("subset")
    r_all, r_bal = float(mid.loc["all", "rate_ratio"]), float(mid.loc["balanced_0.2_0.8", "rate_ratio"])
    rate = ph.set_index("phase")["rate"]
    lo_mask = rb.rating_band.map(lambda b: b.startswith("<") or int(b.split("-")[0].rstrip("+")) < 1000)
    hi_mask = rb.rating_band.map(lambda b: not b.startswith("<") and int(b.split("-")[0].rstrip("+")) >= 2000)
    lo, hi = _pooled(rb[lo_mask]), _pooled(rb[hi_mask])
    _question(1, "How do blunder rates vary by clock, rating and game phase?",
              f"Time pressure is associated with about {r_all:.1f}× higher blunder risk in the middlegame "
              f"(about {r_bal:.1f}× in balanced positions), stronger players blunder steadily less, and the middlegame "
              f"is the danger zone.")
    _kpis([("Time pressure, middlegame", f"{r_all:.2f}×",
            f"blunder rate under 30 s vs over 2 min · {r_bal:.2f}× in balanced positions"),
           ("Rating", f"{lo:.1%} → {hi:.1%}", "blunder rate below 1000 Elo → 2000 Elo and above"),
           ("Middlegame", f"{rate['middlegame']:.1%}",
            f"of moves are blunders, vs {rate['opening']:.1%} in the opening and {rate['endgame']:.1%} in the endgame")])
    c1, c2 = st.columns([7, 5], gap="medium")
    with c1:
        sub = st.segmented_control("Positions", list(SUBSETS), default="All positions", key="kf_subset",
                                   label_visibility="collapsed")
        cells = cp[(cp.subset == SUBSETS[sub or "All positions"]) & (cp["count"] >= MIN_CELL)]
        st.plotly_chart(C.clock_by_phase(cells), width="stretch",
                        config=T.PLOTLY_CONFIG)
    with c2:
        st.markdown('<div class="br-small" style="padding:.45rem 0 .55rem">Blunder rate by rating band (all moves)</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(C.rating_curve(rb), width="stretch", config=T.PLOTLY_CONFIG)
    n = int(cp[cp.subset == "all"]["count"].sum())
    st.caption(f"{n / 1e6:.1f}M analysed blitz and rapid moves (Lichess, Sep 2025). Error bars: 95% intervals "
               f"(bootstrap over games for the clock chart, Wilson for ratings); cells with < {MIN_CELL:,} moves hidden. A blunder loses ≥ 20 points of win chance. "
               "These are associations, not causal effects.")


def _q2():
    mm = _metrics()
    base = float(mm["slices"]["test"]["blunder_rate"])
    ap_a = float(mm["models"]["a_rating_clock_timecontrol"]["lightgbm_calibrated"]["average_precision"])
    ap_b = float(mm["models"]["b_plus_board_eval"]["lightgbm_calibrated"]["average_precision"])
    _question(2, "Do board features improve the estimate beyond rating, clock and time control?",
              f"Yes. The position-aware model is about {ap_b / base:.1f}× better than chance at ranking blunders, "
              f"while rating, clock and time control alone barely beat chance ({ap_a / base:.1f}×).")
    c1, c2 = st.columns([5, 7], gap="medium")
    with c1:
        st.markdown(
            '<div class="br-kpistack">'
            + T.kpi("Chance level", f"{base:.1%}", "blunder rate in the test games: the AP of guessing at random")
            + T.kpi("Rating + clock + time control", f"AP {ap_a:.3f}", f"{ap_a / base:.1f}× chance · LightGBM (a)")
            + T.kpi("+ board features and eval", f"AP {ap_b:.3f}",
                    f"{ap_b / base:.1f}× chance · {ap_b / ap_a:.1f}× the model without the board · LightGBM (b)")
            + "</div>", unsafe_allow_html=True)
    with c2:
        rows = pd.DataFrame({"label": ["Constant base rate", "LightGBM (a)<br>rating + clock + time control",
                                       "LightGBM (b)<br>+ board features"],
                             "average_precision": [base, ap_a, ap_b], "colour": [T.MUTED, "#4E7A2F", T.GREEN]})
        st.plotly_chart(C.ap_bars(rows, base), width="stretch", config=T.PLOTLY_CONFIG)
    te = mm["slices"]["test"]
    st.caption(f"Average precision on {te['moves'] / 1e6:.1f}M moves from {te['games']:,} later games (temporal split), "
               "calibrated models. AP rewards putting the real blunders at the top of the ranking; for a random ranking "
               "it equals the blunder rate. Details in About the model.")


def _move_label(ply: int, sans) -> str:
    return f"{(ply + 1) // 2}{'.' if ply % 2 == 1 else '...'} {sans[ply - 1]}"


def _clock(sec: float) -> str:
    return f"{sec:.0f} s" if sec < 60 else fmt_clock(sec)


def _q3():
    moves, games = load_games()
    gid = pick_demo_game()
    game = games.set_index("game_id").loc[gid]
    rp = replay_game(game.uci_moves)
    gm = moves[moves.game_id == gid].assign(risk=score_sample().loc[lambda d: d.game_id == gid, "risk"].to_numpy())
    top = gm[gm.target_blunder == 1].sort_values("ply").head(3)   # the demo game's real blunders, in game order
    if top.empty:   # fallback demo without blunders: show its riskiest turns
        top = gm.sort_values("risk", ascending=False).head(3).sort_values("ply")
    ex = explain(top)
    avg = average_risk()
    picked = [(r, R.reasons_from_row(ex.row(i))) for i, (_, r) in enumerate(top.iterrows())]

    totals: dict[str, float] = {}
    for i in range(len(top)):
        for g, s in R.group_shap(dict(zip(ex.values.columns, ex.values.iloc[i]))).items():
            totals[g] = totals.get(g, 0.0) + max(s, 0.0)
    top_groups = [g for g, _ in sorted(totals.items(), key=lambda kv: -kv[1])[:3]]
    drivers = [R.GROUP_PLAIN.get(g, g) for g in top_groups]
    imp = global_importance()
    imp_g = imp.assign(group=imp.feature.map(lambda f: R.GROUP_OF.get(f, f))).groupby("group").mean_abs_shap.sum()
    lo, hi = float(top.risk.min()), float(top.risk.max())
    n_bl = int(top.target_blunder.sum())
    what = f"{n_bl} real blunder{'s' if n_bl != 1 else ''}" if n_bl == len(top) else f"{len(top)} riskiest turns"

    mult = float(top.risk.mean()) / avg
    mult_txt = f"{mult:.0f}×" if abs(mult - round(mult)) < 0.25 else f"{mult:.1f}×"
    seen = "rated these blunders as riskier than usual" if mult >= 1.5 else "gave these moves"
    _question(3, "Which features make a specific position risky?",
              f"The model {seen}: it gave the demo game's {what} about {mult_txt} the average risk. "
              f"Main reasons: {', '.join(drivers[:-1])}, and {drivers[-1]}.")
    st.markdown('<div class="br-small br-qnote">Each card: the position before the move, the risk the model gave it, '
                'what actually happened, and the 3 factors that raised the risk most.</div>', unsafe_allow_html=True)
    _kpis([("Model risk on these blunders", f"{T.fmt_risk(lo)} → {T.fmt_risk(hi)}",
            f"{T.fmt_mult(lo / avg)} to {T.fmt_mult(hi / avg)} the average move ({avg:.1%})"),
           ("Blunders under 30 s", f"{int((top.clock_start < 30).sum())} of {len(top)} under 30 s",
            "time pressure, as in Q1"),
           ("Strongest driver overall", R.GROUP_NAMES[imp_g.idxmax()].capitalize(),
            "largest mean |SHAP| over the sample moves")])
    cols = st.container(key="kf_cards").columns(3, gap="medium")
    for i, (col, (r, reasons)) in enumerate(zip(cols, picked)):
        ply = int(r.ply)
        side = "white" if ply % 2 == 1 else "black"
        label = _move_label(ply, rp.sans)
        band, colour = T.risk_band(float(r.risk))
        svg = B.board_svg(rp.boards[ply - 1], rp.moves[ply - 2] if ply >= 2 else None, rp.moves[ply - 1],
                          bool(r.target_blunder), flipped=(side == "black"), size=300)
        items = "".join(f"<li>{p}</li>" for p, _ in reasons) or "<li>no feature raises the risk</li>"
        change = -float(r.target_drop) * 100
        outcome = T.pill(f"{change:+.0f} pts · " + ("BLUNDER" if r.target_blunder == 1 else "no blunder"),
                         "danger" if r.target_blunder == 1 else "green")
        with col, st.container(border=True, key=f"kf_card_{i}"):
            st.markdown(
                f'<div class="br-mini"><div class="brd">{svg}</div><div class="info">'
                f'<div class="mv">{label}</div><div class="br-small">{side.title()} to move · {_clock(r.clock_start)} left</div>'
                f'<div class="risk" style="color:{colour}">{T.fmt_risk(r.risk)}</div><div class="br-small">{band} risk (calibrated)</div>'
                f'<div class="br-small" style="margin-top:.35rem">What happened (win chance):</div>'
                f'<div style="margin:.35rem 0">{outcome}</div>'
                f'</div></div><div class="br-small" style="margin-top:.5rem">WHY: TOP 3 REASONS (SHAP)</div>'
                f'<ul class="br-reasons">{items}</ul>', unsafe_allow_html=True)
            with st.container(key=f"kf_btns_{i}", gap="small"):
                if st.button("Open in Game replay", key=f"kf_open_{ply}", icon=":material/replay:", width="stretch"):
                    open_in_replay(ply, DEMO, gid)
                st.link_button("Analyse on Lichess ↗", B.lichess_url(rp.boards[ply - 1]), width="stretch",
                               help="Open this position on the Lichess analysis board (new tab)")
    st.markdown('<div class="br-small" style="margin:.3rem 0 0 0">The demo game is from the training period, so it illustrates '
                'the explanations; predictive performance is measured on later games (Q2).</div>', unsafe_allow_html=True)
    peak = gm.loc[gm.risk.idxmax()]
    if int(peak.target_blunder) != 1:
        st.markdown(f'<div class="br-small" style="margin:.3rem 0 1rem 0">The highest-risk turn of this game '
                    f'({T.fmt_risk(peak.risk)}, move {_move_label(int(peak.ply), rp.sans)}) did not become a blunder: the score is '
                    f'a probability, not a prediction.</div>', unsafe_allow_html=True)
    st.caption(f"Demo game: {game.speed} {game.time_control}, White {game.white_elo} vs Black {game.black_elo}, the same "
               "game the replay opens with. Reasons are the feature groups with the largest positive SHAP values, in words.")


def render():
    total = int(_csv("by_phase.csv")["count"].sum())
    T.hero("Key findings", "Blunder Radar helps blitz and rapid players choose which positions to revisit: it estimates, "
           "at the start of every turn, the risk that the next move is a blunder, and explains why. "
           f"Three questions, answered from {total / 1e6:.0f}M analysed Lichess moves.")
    with st.container(key="kf_page"):   # block spacing for this page: theme.py, "Key findings layout"
        for block in (_q1, _q2, _q3):
            with st.container(border=True):
                block()
