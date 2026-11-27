"""Page 1 - Game replay: board, clocks, move list, risk timeline and per-move SHAP waterfall."""
import streamlit as st

from blunder_radar import board as B
from blunder_radar import charts as C
from blunder_radar import theme as T
from blunder_radar.data import game_label, load_games, replay_game
from blunder_radar.model import explain, load_model, score_sample


def _model_banner(model):
    if getattr(model, "is_mock", False):
        st.markdown('<div class="br-banner"><b>Preview model.</b> Risks and SHAP values come from a placeholder '
                    'additive model until the trained model is plugged in. Games, boards, clocks and the actual '
                    'blunders are real Lichess data.</div>', unsafe_allow_html=True)


def _set_ply(v):
    st.session_state.ply = v


def render():
    moves, games = load_games()
    model = load_model()
    scores = score_sample()
    moves = moves.assign(risk=scores["risk"].to_numpy())
    base_rate = float(moves["target_blunder"].mean())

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
        ids = g.game_id.tolist()
        by_id = games.set_index("game_id")
        gid = st.selectbox(f"Game ({len(ids)} bundled)", ids, format_func=lambda i: game_label(by_id.loc[i]), key="game_id")
        st.caption("Real rated Lichess games (Sep 2025) with engine evals and clocks. Player names are not stored.")

    game = by_id.loc[gid]
    game["game_id"] = gid
    rp = replay_game(game.uci_moves)
    gm = moves[moves.game_id == gid].copy()
    gm["san"] = [rp.sans[p - 1] for p in gm.ply]
    n = len(rp.sans)
    row_by_ply = gm.set_index("ply")

    if st.session_state.get("_ply_game") != gid:
        st.session_state._ply_game = gid
        st.session_state.ply = 1
    st.session_state.ply = min(max(1, st.session_state.get("ply", 1)), n)

    T.hero("Game replay", "Step through a real game. At every turn the radar estimates the risk that the move about "
           "to be played is a blunder (losing ≥ 20 points of win chance), using only what the player knew before moving.")
    _model_banner(model)
    st.markdown(B.game_header(game), unsafe_allow_html=True)

    ply = st.session_state.ply
    have = ply in row_by_ply.index
    r = row_by_ply.loc[ply] if have else None
    side_to_move = "white" if ply % 2 == 1 else "black"

    left, right = st.columns([5, 6], gap="large")
    with left:
        c1, c2 = st.columns(2)
        flipped = c1.toggle("Flip board", key="flip")
        show_arrow = c2.toggle("Show move played", value=True, key="show_arrow")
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
        st.markdown(strips[top] + B.board_with_bar(svg, B.eval_bar(wc_white, ev_white, flipped)) + strips[bottom],
                    unsafe_allow_html=True)

        b1, b2, b3, b4, b5 = st.columns([1, 1, 1, 1, 2.2])
        b1.button("⏮", on_click=_set_ply, args=(1,), width="stretch", help="First move")
        b2.button("◀", on_click=_set_ply, args=(max(1, ply - 1),), width="stretch", help="Previous move")
        b3.button("▶", on_click=_set_ply, args=(min(n, ply + 1),), width="stretch", help="Next move", type="primary")
        b4.button("⏭", on_click=_set_ply, args=(n,), width="stretch", help="Last move")
        blunder_plies = sorted(gm.loc[gm.target_blunder == 1, "ply"].tolist())
        nxt_bl = next((p for p in blunder_plies if p > ply), blunder_plies[0] if blunder_plies else None)
        b5.button("Next blunder ⚠", on_click=_set_ply, args=(nxt_bl or ply,), disabled=not blunder_plies,
                  width="stretch")
        st.slider("Move", 1, n, key="ply", label_visibility="collapsed")

    with right:
        move_no = f"{(ply + 1) // 2}{'.' if side_to_move == 'white' else '...'} {rp.sans[ply - 1]}"
        st.markdown(f"### {move_no} <span class='br-small'>· {side_to_move.title()} to move · ply {ply} of {n}</span>",
                    unsafe_allow_html=True)
        if have:
            st.markdown(B.risk_card(float(r.risk), base_rate, int(r.target_blunder), float(r.target_drop)),
                        unsafe_allow_html=True)
            ex = explain(gm[gm.ply == ply])
            st.plotly_chart(C.shap_waterfall(ex.row(0), ex.base_value, title="Why this risk? SHAP explanation"),
                            width="stretch", config=T.PLOTLY_CONFIG)
            st.caption("Bars show how each feature moves this turn's predicted log-odds of a blunder away from the "
                       "average move. Red pushes the risk up and green pulls it down. The end labels convert to probability.")
        else:
            st.markdown('<div class="br-card"><h4>Not analysed</h4><span class="br-muted">This ply has no engine eval '
                        'or clock in the source data, so it was left out of the dataset (≈0.5% of plies).</span></div>',
                        unsafe_allow_html=True)

    st.markdown("### Risk timeline")
    tl, ml = st.columns([8, 3], gap="medium")
    with tl:
        st.plotly_chart(C.risk_timeline(gm, ply, base_rate, n), width="stretch", config=T.PLOTLY_CONFIG)
    with ml:
        risk_by_ply = dict(zip(gm.ply, gm.risk))
        st.markdown(B.move_list(rp.sans, risk_by_ply, set(blunder_plies), ply), unsafe_allow_html=True)
        legend = " ".join(f'<span class="dot" style="display:inline-block;width:8px;height:8px;border-radius:50%;'
                          f'background:{c};margin:0 .25rem 0 .5rem"></span>{l}' for _, l, c in T.RISK_BANDS)
        st.markdown(f'<div class="br-small" style="margin-top:.4rem">{legend}<br><b style="color:#FF7A6B;margin-left:.5rem">??</b> actual blunder · grey = not analysed</div>',
                    unsafe_allow_html=True)

    with st.expander("Model inputs for this turn"):
        if have:
            cols = [c for c in getattr(model, "features", []) if c in gm.columns]
            st.dataframe(gm[gm.ply == ply][cols].T.rename(columns=lambda _: "value"), width="stretch")
        else:
            st.write("No data for this ply.")
