"""Page 3 - About the model: global SHAP importance, model comparison, calibration, limitations."""
import pandas as pd
import streamlit as st

from blunder_radar import charts as C
from blunder_radar import theme as T
from blunder_radar.data import REPORTS, load_baseline_metrics, load_games
from blunder_radar.model import global_importance, load_model


def _model_name(key: str) -> str:
    k = key.lower()
    if "lgbm" in k or "lightgbm" in k or "gbm" in k:
        return "LightGBM"
    if k.startswith("a_"):
        return "Logistic (a) rating + clock"
    if k.startswith("b_"):
        return "Logistic (b) + board + eval"
    return key


def _tables(metrics: dict):
    ap_rows, cal_rows, summary = [], [], []
    for key, m in metrics.get("models", {}).items():
        name = _model_name(key)
        summary.append({"Model": name, "Features": len(m.get("features", [])),
                        "Average precision": m.get("average_precision"), "ROC-AUC": m.get("roc_auc"),
                        **{f"AP {s}": v.get("average_precision") for s, v in m.get("by_speed", {}).items()}})
        for s, v in m.get("by_speed", {}).items():
            ap_rows.append({"model": name, "speed": s, "average_precision": v["average_precision"], "placeholder": False})
        for c in m.get("calibration_by_speed_decile", []):
            cal_rows.append({"model": name, **c, "placeholder": False})
    return pd.DataFrame(ap_rows), pd.DataFrame(cal_rows), pd.DataFrame(summary)


def render():
    moves, games = load_games()
    model = load_model()
    metrics = load_baseline_metrics()

    T.hero("About the model", "What the radar looks at, how well it ranks risky moves, and where it should not be trusted.")

    # ---------- headline numbers ----------
    k = st.columns(4)
    if metrics:
        k[0].markdown(T.kpi("Training moves", f"{metrics['train_moves_used'] / 1e6:.1f}M",
                            f"{metrics['train_games']:,} games before {metrics['split_threshold_utc'][:10]}"), unsafe_allow_html=True)
        k[1].markdown(T.kpi("Test moves", f"{metrics['test_moves'] / 1e6:.1f}M",
                            f"{metrics['test_games']:,} later games (temporal split)"), unsafe_allow_html=True)
        k[2].markdown(T.kpi("Blunder rate", f"{metrics['test_blunder_rate']:.1%}", "test set, ≥ 20 pts win chance lost"),
                      unsafe_allow_html=True)
        best = max(metrics["models"].items(), key=lambda kv: kv[1]["average_precision"])
        k[3].markdown(T.kpi("Best average precision", f"{best[1]['average_precision']:.3f}",
                            f"{_model_name(best[0])} · {best[1]['average_precision'] / metrics['test_blunder_rate']:.1f}× chance"),
                      unsafe_allow_html=True)
    else:
        for col, (lab, sub) in zip(k, [("Training moves", "pending"), ("Test moves", "pending"),
                                       ("Blunder rate", f"{moves.target_blunder.mean():.1%} in the bundled sample"),
                                       ("Best average precision", "pending")]):
            col.markdown(T.kpi(lab, "–", sub), unsafe_allow_html=True)
    st.write("")

    # ---------- global SHAP ----------
    st.markdown("### Global feature importance")
    c1, c2 = st.columns([7, 4], gap="large")
    with c1:
        imp = global_importance()
        st.plotly_chart(C.global_importance(imp), width="stretch", config=T.PLOTLY_CONFIG)
    with c2:
        mock = getattr(model, "is_mock", False)
        st.markdown(
            f'<div class="br-banner {"" if mock else "ok"}"><b>{"Placeholder model" if mock else "Trained model"}.</b> '
            f'{"Computed on the mock additive model, so it shows the method, not the final result." if mock else "Computed from the stored SHAP values."}'
            '</div>'
            '<div class="br-card"><h4>How to read it</h4><span class="br-muted">Each bar is the average absolute SHAP '
            f'value of a feature over all {len(moves):,} moves of the {len(games)} bundled games: how far, on '
            'average, the feature moves a single prediction away from the average move (in log-odds). '
            'It measures influence, not direction. Use the per-move waterfalls on the replay page for direction.</span></div>'
            '<div class="br-card"><h4>What we expect</h4><span class="br-muted">The EDA suggests the position matters '
            'most: adding board features and the eval nearly doubles average precision (0.060 → 0.105). '
            'Rating and time pressure come next, and the speed itself matters little.</span></div>',
            unsafe_allow_html=True)

    # ---------- model comparison ----------
    st.markdown("### Model comparison")
    if metrics:
        ap, cal, summary = _tables(metrics)
        has_lgbm = "LightGBM" in set(summary.Model)
        if not has_lgbm:
            st.markdown('<div class="br-banner"><b>LightGBM pending.</b> The bars and curves show the two logistic '
                        'regression baselines from <code>reports/baseline_metrics.json</code>. LightGBM will appear '
                        'here automatically once its metrics are added to that file.</div>', unsafe_allow_html=True)
        m1, m2 = st.columns([5, 7], gap="large")
        with m1:
            st.markdown("**Average precision by speed**")
            st.plotly_chart(C.model_comparison(ap, metrics["test_blunder_rate"]), width="stretch", config=T.PLOTLY_CONFIG)
        with m2:
            st.markdown("**Calibration by speed (test deciles)**")
            st.plotly_chart(C.calibration(cal), width="stretch", config=T.PLOTLY_CONFIG)
        st.caption("The baselines use class_weight='balanced', so their probabilities are inflated by design (curves sit "
                   "far below the diagonal). Judge them on ranking (AP, ROC-AUC) and on whether the curve rises "
                   "steadily. Both do. In model (b) the riskiest decile blunders about 50× more often than the safest.")
        fmt = {c: "{:.3f}" for c in summary.columns if c not in ("Model", "Features")}
        st.dataframe(summary.style.format(fmt, na_rep="–"), width="stretch", hide_index=True)
    else:
        st.info("No reports/baseline_metrics.json found yet. Model metrics will appear here once training has run.")

    # ---------- EDA figures ----------
    figs = [("By rating", "blunder_by_rating.png"), ("By clock", "blunder_by_clock.png"),
            ("Clock × speed", "blunder_by_clock_speed.png"), ("By phase", "blunder_by_phase.png"),
            ("By speed", "blunder_by_speed.png")]
    figs = [(t, REPORTS / "figures" / f) for t, f in figs if (REPORTS / "figures" / f).exists()]
    if figs:
        st.markdown("### Exploratory findings")
        tabs = st.tabs([t for t, _ in figs])
        for tab, (_, path) in zip(tabs, figs):
            with tab:
                st.image(str(path), width=860)

    # ---------- limitations ----------
    st.markdown("### Limitations")
    l1, l2 = st.columns(2, gap="large")
    l1.markdown(
        '<div class="br-card"><h4>Data</h4><ul class="br-muted">'
        '<li><b>Selection bias:</b> only games with Lichess engine analysis are included (8.9% of blitz, 17.5% of rapid). '
        'Analysis is requested more often for games players care about, so the rates may not hold for all games.</li>'
        '<li><b>One month</b> (September 2025) of blitz and rapid. Bullet and classical are not modelled.</li>'
        '<li><b>Eval caps:</b> mates and evals beyond ±10 pawns are capped, and the engine depth is whatever Lichess used.</li>'
        '<li>≈0.5% of plies are dropped because their eval or clock is missing.</li></ul></div>', unsafe_allow_html=True)
    l2.markdown(
        '<div class="br-card"><h4>Model & interpretation</h4><ul class="br-muted">'
        '<li><b>Saturation:</b> a move cannot drop 20 points of win chance when the game is already decided, so risk '
        'is low in lost and won positions by construction.</li>'
        '<li><b>Associations, not causes:</b> SHAP explains the model, not the player. Time pressure and game stage are '
        'correlated (most blitz moves with > 5 min left are opening moves).</li>'
        '<li><b>Probabilities:</b> class-weighted models overstate absolute risk. Use them for ranking unless they are recalibrated.</li>'
        '<li><b>The eval is an input:</b> it is known before the move, but a human player cannot see it.</li></ul></div>',
        unsafe_allow_html=True)

    with st.expander("Definitions"):
        st.markdown(
            "- **Blunder**: a move that lowers the mover's win chance by at least 20 points, with win chance = "
            "1 / (1 + e^(−0.368 × eval in pawns)) (Lichess formula).\n"
            "- **Clock at the start of the turn**: the mover's clock after their previous move, increments included.\n"
            "- **Phase**: endgame if the non-pawn material of both sides is ≤ 26 (N = B = 3, R = 5, Q = 9); otherwise "
            "opening up to move 10, then middlegame.\n"
            "- **King exposure**: squares of the 3×3 zone around the mover's king that the opponent attacks.\n"
            "- **SHAP**: additive attribution of one prediction (in log-odds) to each feature, relative to the average prediction.")
