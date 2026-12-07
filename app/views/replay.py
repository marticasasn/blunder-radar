"""Game replay: board, clocks, risk card, per-move SHAP waterfall, risk timeline and the positions to revisit."""
import pandas as pd
import streamlit as st

from blunder_radar import board as B
from blunder_radar import charts as C
from blunder_radar import reasons as R
from blunder_radar import theme as T
from blunder_radar.data import fmt_clock, game_label, load_games, pick_demo_game, replay_game
from blunder_radar.model import average_risk, explain, load_model, score_sample
from views.nav import DEMO


def _model_banner(model):
    if getattr(model, "is_mock", False):
        st.markdown('<div class="br-banner thin" title="Risks and SHAP values come from a placeholder additive model '
                    'until the trained model is plugged in. Games, boards, clocks and the actual blunders are real '
                    'Lichess data."><b>Preview model:</b> risk and SHAP are placeholders. Games, clocks and blunders '
                    'are real.</div>', unsafe_allow_html=True)


WF_NOTE = ("SHAP contributions are in log-odds of the raw model; the risk card shows the calibrated probability. "
           "The dashed line is the model baseline (mean log-odds), which is lower than the average predicted risk.")
INFO = ("Step through a real game. At every turn the radar estimates the risk that the move about to be played is a "
        "blunder (losing at least 20 points of win chance), using the position, clocks and ratings at the start of the turn. "
        "The SHAP waterfall shows which features raise (red) or lower (green) the raw score from the model baseline.")


def _set_ply(v):
    st.session_state.ply = v


def positions_to_revisit(gm, n: int = 5):
    """Up to n plies worth reviewing: real blunders first (largest win-chance loss first), then the highest predicted risk.
    Returns (row, reasons) pairs, reasons from the shared plain-language mapping."""
    bl = gm[gm.target_blunder == 1].sort_values("target_drop", ascending=False)
    rest = gm[gm.target_blunder != 1].sort_values("risk", ascending=False)
    pick = bl.head(n)
    pick = pick if len(pick) >= n else pd.concat([pick, rest.head(n - len(pick))])
    if pick.empty:
        return []
    ex = explain(pick)
    return [(r, R.reasons_from_row(ex.row(i))) for i, (_, r) in enumerate(pick.iterrows())]


def _revisit_panel(gm, sans, ply, boards):
    items = positions_to_revisit(gm)
    if not items:
        st.caption("No analysed moves in this game.")
        return
    for r, reasons in items:
        p = int(r.ply)
        side = "White" if p % 2 == 1 else "Black"
        lab = f"{(p + 1) // 2}{'.' if p % 2 == 1 else '...'} {sans[p - 1]}"
        _, col = T.risk_band(float(r.risk))
        tag = (f'<span style="color:{T.DANGER}">blunder, {-float(r.target_drop) * 100:+.0f} pts</span>'
               if r.target_blunder == 1 else "high predicted risk")
        c1, c2, c3 = st.columns([1.1, 9, 1], gap="small", vertical_alignment="center")
        c1.button(lab, key=f"rv_{p}", on_click=_set_ply, args=(p,), width="stretch",
                  type="primary" if p == ply else "secondary")
        c2.markdown(f'<div class="br-rv"><div class="top">{side} · {fmt_clock(r.clock_start)} left · '
                    f'<span style="color:{col}">risk {T.fmt_risk(r.risk)}</span> · {tag}</div>'
                    f'<div class="why" title="{R.sentence(reasons)}">{R.sentence(reasons)}</div></div>', unsafe_allow_html=True)
        c3.markdown(B.lichess_link(boards[p - 1], "Lichess ↗"), unsafe_allow_html=True)


def render():
    moves, games = load_games()
    model = load_model()
    scores = score_sample()
    moves = moves.assign(risk=scores["risk"].to_numpy())
    avg_risk = average_risk()   # reference "average move": mean predicted risk over the bundled moves

    # ---------- sidebar: game picker ----------
    with st.sidebar:
        st.markdown("#### Pick a game")
        speed = st.segmented_control("Speed", ["All", "Blitz", "Rapid"], default="All", key="speed_filter")
        order = st.selectbox("Sort by", ["Most blunders", "Most recent", "Highest rated", "Largest rating gap"], key="game_order")
        g = games if speed in (None, "All") else games[games.speed == speed.lower()]
        if order == "Most blunders":
            g = g.sort_values(["n_blunders", "n_plies"], ascending=False)
        elif order == "Most recent":
            g = g.sort_values("utc_datetime", ascending=False)
        elif order == "Highest rated":
            g = g.assign(avg=(g.white_elo + g.black_elo) / 2).sort_values("avg", ascending=False)
        else:
            g = g.assign(gap=(g.white_elo - g.black_elo).abs()).sort_values("gap", ascending=False)
        demo_id = pick_demo_game()
        ids = [DEMO] + g.game_id.tolist()
        by_id = games.set_index("game_id")
        choice = st.selectbox(f"Game ({len(ids) - 1} bundled)", ids, key="game_id",
                              format_func=lambda i: "★ Demo game" if i == DEMO
                              else game_label(by_id.loc[i]))
        gid = demo_id if choice == DEMO else choice
        demo_date = by_id.loc[demo_id].utc_datetime
        st.caption(f"★ Demo: a blitz game from {demo_date.day} {demo_date:%b %Y} (training period), both players 1400-1900, "
                   "picked automatically for its time-pressure blunders. All games are real rated Lichess games (Sep 2025); player names are not stored.")

    game = by_id.loc[gid]
    game["game_id"] = gid
    rp = replay_game(game.uci_moves)
    gm = moves[moves.game_id == gid].copy()
    gm["san"] = [rp.sans[p - 1] for p in gm.ply]
    n = len(rp.sans)
    row_by_ply = gm.set_index("ply")

    if st.session_state.get("_ply_game") != gid:   # a game was just opened: start at its first position to revisit
        st.session_state._ply_game = gid
        first = positions_to_revisit(gm, n=1)
        st.session_state.ply = int(first[0][0].ply) if first else 1
    st.session_state.ply = min(max(1, st.session_state.get("ply", 1)), n)

    T.page_title("Game replay", INFO)
    _model_banner(model)
    st.markdown(B.game_header(game), unsafe_allow_html=True)

    ply = st.session_state.ply
    have = ply in row_by_ply.index
    r = row_by_ply.loc[ply] if have else None
    side_to_move = "white" if ply % 2 == 1 else "black"

    flipped = st.session_state.get("flip", False)
    show_arrow = st.session_state.get("show_arrow", True)
    left, right = st.container(key="replay_top").columns([4, 9], gap="medium")   # widths set in theme.py
    with left:
        bd = rp.boards[ply - 1]
        lastmove = rp.moves[ply - 2] if ply >= 2 else None
        nxt = rp.moves[ply - 1] if show_arrow else None
        blunder = bool(have and r.target_blunder == 1)
        svg = B.board_svg(bd, lastmove, nxt, blunder, flipped=flipped)

        # clocks at the start of this turn
        if have:
            mover, opp = float(r.clock_start), float(r.opponent_clock)
            clocks = {side_to_move: mover, ("black" if side_to_move == "white" else "white"): opp}
            wc_white = r.win_chance_start if side_to_move == "white" else 1 - r.win_chance_start
            ev_white = r.eval_start if side_to_move == "white" else -r.eval_start
        else:
            clocks, wc_white, ev_white = {"white": None, "black": None}, 0.5, 0.0
        top, bottom = ("white", "black") if flipped else ("black", "white")
        strips = {c: B.player_strip(c, int(game[f"{c}_elo"]), clocks[c], c == side_to_move, int(game[f"{c}_blunders"]))
                  for c in ("white", "black")}
        st.markdown('<div class="br-left">' + strips[top] + B.board_with_bar(svg, B.eval_bar(wc_white, ev_white, flipped))
                    + strips[bottom] + '<div class="br-boardkey"><span class="sq"></span>yellow: previous move · '
                    '<span class="ar">➜</span> arrow: move played next</div></div>', unsafe_allow_html=True)

        blunder_plies = sorted(gm.loc[gm.target_blunder == 1, "ply"].tolist())
        nxt_bl = next((p for p in blunder_plies if p > ply), blunder_plies[0] if blunder_plies else None)
        # one wrapping row: four 44 px icon buttons and settings, then "Next blunder" (own row if space runs out)
        with st.container(key="replay_ctl", horizontal=True):
            st.button("", icon=":material/first_page:", key="ctl_first", on_click=_set_ply, args=(1,), help="First move")
            st.button("", icon=":material/chevron_left:", key="ctl_prev", on_click=_set_ply, args=(max(1, ply - 1),),
                      help="Previous move")
            st.button("", icon=":material/chevron_right:", key="ctl_next", on_click=_set_ply, args=(min(n, ply + 1),),
                      help="Next move", type="primary")
            st.button("", icon=":material/last_page:", key="ctl_last", on_click=_set_ply, args=(n,), help="Last move")
            with st.popover("", icon=":material/settings:", key="ctl_settings", help="Board options"):
                st.toggle("Flip board", key="flip")
                st.toggle("Show move played", value=True, key="show_arrow")
            st.button("Next blunder", icon=":material/warning:", key="ctl_next_blunder", on_click=_set_ply,
                      args=(nxt_bl or ply,), disabled=not blunder_plies)
        st.slider("Move", 1, n, key="ply", label_visibility="collapsed")

    with right:
        move_no = f"{(ply + 1) // 2}{'.' if side_to_move == 'white' else '...'} {rp.sans[ply - 1]}"
        st.markdown(f"<div class='br-movehead'>Start of {side_to_move.title()}'s turn {(ply + 1) // 2} "
                    f"<span class='br-small'>· ply {ply} of {n}</span>"
                    f"<div class='br-nextmove'>Move played next: <b>{move_no}</b> (the arrow on the board) · "
                    f"{B.lichess_link(rp.boards[ply - 1])}</div></div>",
                    unsafe_allow_html=True)
        if have:
            st.markdown(B.risk_card(float(r.risk), avg_risk, int(r.target_blunder), float(r.target_drop), move_no),
                        unsafe_allow_html=True)
            ex = explain(gm[gm.ply == ply])
            wf = C.shap_waterfall(ex.row(0), ex.base_value, max_features=9, calibrated=float(r.risk))
            wf.update_layout(height=None)   # as tall as the board: .st-key-wf_box in theme.py
            st.markdown(f'<div class="br-wftitle">Why this risk? SHAP explanation (red raises it, green lowers it)'
                        f'<span class="br-info">i<span class="br-tip">{WF_NOTE}</span></span></div>',
                        unsafe_allow_html=True)
            with st.container(key="wf_box"):
                st.plotly_chart(wf, width="stretch", height="stretch", config=T.PLOTLY_CONFIG)
        else:
            st.markdown('<div class="br-card"><h4>Not analysed</h4><span class="br-muted">This ply has no engine eval '
                        'or clock in the source data, so it was left out of the dataset (≈0.5% of plies).</span></div>',
                        unsafe_allow_html=True)

    st.markdown('<div class="br-section-title" role="heading" aria-level="3">Risk timeline</div>', unsafe_allow_html=True)
    st.plotly_chart(C.risk_timeline(gm, ply, avg_risk, n), width="stretch", config=T.PLOTLY_CONFIG)
    t_rv, t_ml, t_in = st.tabs(["Positions to revisit", "Move list", "Model inputs"])
    with t_rv, st.container(key="rv_panel"):
        _revisit_panel(gm, rp.sans, ply, rp.boards)
    with t_ml:
        risk_by_ply = dict(zip(gm.ply, gm.risk))
        st.markdown(B.move_list(rp.sans, risk_by_ply, set(blunder_plies), ply), unsafe_allow_html=True)
        legend = " ".join(f'<span class="dot" style="display:inline-block;width:8px;height:8px;border-radius:50%;'
                          f'background:{c};margin:0 .25rem 0 .5rem"></span>{l}' for _, l, c in T.RISK_BANDS)
        st.markdown(f'<div class="br-small" style="margin-top:.4rem">{legend}<br><b style="color:#FF7A6B;margin-left:.5rem">??</b> actual blunder · grey = not analysed</div>',
                    unsafe_allow_html=True)
    with t_in:
        if have:
            cols = [c for c in getattr(model, "features", []) if c in gm.columns]
            st.dataframe(r[cols].astype("string").to_frame(f"Value at ply {ply}"), width="stretch", height=200)
        else:
            st.write("No data for this ply.")
