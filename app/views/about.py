"""Page 3 - About the model: real comparison (model_metrics.json), calibration, SHAP, robustness, limitations."""
import json

import pandas as pd
import streamlit as st

from blunder_radar import charts as C
from blunder_radar import theme as T
from blunder_radar.data import REPORTS, ROOT, load_baseline_metrics, load_games
from blunder_radar.model import average_risk, global_importance, load_model

MODEL_METRICS = REPORTS / "model_metrics.json"
CLOCK_EFFECT = ROOT / "tableau" / "clock_effect_by_phase.csv"
SETS = {"a_rating_clock_timecontrol": ("a", "rating + clock + time control"),
        "b_plus_board_eval": ("b", "+ board features + eval")}


def _load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _comparison(mm: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summary table, AP by speed, calibration deciles from reports/model_metrics.json."""
    base = mm["slices"]["test"]["blunder_rate"]
    rows = [{"Model": "Constant base rate", "Features": "–", "Class-weighted": "–", "Calibrated": "–",
             "AP": base, "ROC-AUC": 0.5, "Brier": mm.get("constant_base_rate_brier_test")}]
    ap, cal = [], []
    for kind in ("logistic", "lightgbm"):
        for key, (tag, desc) in SETS.items():
            m = mm["models"].get(key)
            if not m:
                continue
            if kind == "logistic":
                lo, lo_iso = m["baseline_logistic"], m.get("baseline_logistic_isotonic", {})
                rows.append({"Model": f"Logistic ({tag})", "Features": desc, "Class-weighted": "yes",
                             "Calibrated": "no (Brier after isotonic)", "AP": lo["average_precision"],
                             "ROC-AUC": lo["roc_auc"], "Brier": lo_iso.get("brier")})
            else:
                lg = m["lightgbm_calibrated"]
                rows.append({"Model": f"LightGBM ({tag})", "Features": desc, "Class-weighted": "no",
                             "Calibrated": "yes (isotonic)", "AP": lg["average_precision"], "ROC-AUC": lg["roc_auc"],
                             "Brier": lg["brier"]})
    for key, (tag, _) in SETS.items():
        m = mm["models"].get(key)
        if not m:
            continue
        for name, src in ((f"Logistic ({tag})", m["baseline_logistic"]), (f"LightGBM ({tag})", m["lightgbm_calibrated"])):
            for s, v in src.get("by_speed", {}).items():
                ap.append({"model": name, "speed": s, "average_precision": v["average_precision"], "placeholder": False})
    b = mm["models"].get("b_plus_board_eval", {}).get("calibration_by_speed_decile", {})
    for name, k in (("LightGBM (b)", "lightgbm_calibrated"), ("LightGBM (b), raw", "lightgbm_uncalibrated")):
        for c in b.get(k, []):
            cal.append({"model": name, **c, "placeholder": False})
    order = ["Logistic (a)", "LightGBM (a)", "Logistic (b)", "LightGBM (b)"]
    ap = pd.DataFrame(ap)
    if len(ap):
        ap = ap.assign(o=ap.model.map(order.index)).sort_values(["o", "speed"]).drop(columns="o")
    return pd.DataFrame(rows), ap, pd.DataFrame(cal)


def _figure_tabs(items):
    items = [(t, REPORTS / "figures" / f) for t, f in items if (REPORTS / "figures" / f).exists()]
    if not items:
        return
    tabs = st.tabs([t for t, _ in items])
    for tab, (_, path) in zip(tabs, items):
        with tab:
            st.image(str(path), width=900)


def render():
    moves, games = load_games()
    model = load_model()
    mm = _load_json(MODEL_METRICS)
    bm = load_baseline_metrics()

    T.hero("About the model", "What the radar looks at, how well it ranks risky moves, and where it should not be trusted.")

    # ---------- headline numbers ----------
    k = st.columns(4)
    if mm:
        te, fit = mm["slices"]["test"], mm["slices"]["fit"]
        lg = mm["models"]["b_plus_board_eval"]["lightgbm_calibrated"]
        k[0].markdown(T.kpi("Training moves", f"{fit['moves'] / 1e6:.1f}M",
                            f"{fit['games']:,} games before {mm['split_threshold_utc'][:10]}"), unsafe_allow_html=True)
        k[1].markdown(T.kpi("Test moves", f"{te['moves'] / 1e6:.1f}M", f"{te['games']:,} later games (temporal split)"),
                      unsafe_allow_html=True)
        k[2].markdown(T.kpi("Blunder rate", f"{te['blunder_rate']:.1%}", "test set, ≥ 20 pts of win chance lost"),
                      unsafe_allow_html=True)
        k[3].markdown(T.kpi("LightGBM (b), calibrated", f"AP {lg['average_precision']:.3f}",
                            f"ROC-AUC {lg['roc_auc']:.3f} · {lg['average_precision'] / te['blunder_rate']:.1f}× chance"),
                      unsafe_allow_html=True)
    else:
        for col, lab in zip(k, ["Training moves", "Test moves", "Blunder rate", "Best model"]):
            col.markdown(T.kpi(lab, "–", "reports/model_metrics.json not found"), unsafe_allow_html=True)
    st.write("")

    # ---------- model comparison ----------
    st.markdown("### Model comparison")
    if mm:
        table, ap, cal = _comparison(mm)
        st.markdown(
            '<div class="br-banner ok"><b>The app model is LightGBM (b).</b> It is <b>not</b> class-weighted and its '
            'probabilities are <b>calibrated</b> with isotonic regression on a later validation slice. The test set is the '
            'last 20% of games and was never used for tuning or calibration. The logistic baselines were trained with '
            "class_weight='balanced', so their raw probabilities are not risks; their Brier score is given after isotonic "
            'calibration.</div>', unsafe_allow_html=True)
        st.dataframe(table.style.format({"AP": "{:.3f}", "ROC-AUC": "{:.3f}", "Brier": "{:.4f}"}, na_rep="–"),
                     width="stretch", hide_index=True)
        st.caption("AP = average precision, which measures how well the model ranks the rare blunders (chance level = "
                   "the blunder rate). Brier = mean squared error of the probabilities (lower is better).")
        m1, m2 = st.columns([5, 6], gap="large")
        with m1:
            st.markdown("**Average precision by speed (test set)**")
            st.plotly_chart(C.model_comparison(ap, mm["slices"]["test"]["blunder_rate"]), width="stretch",
                            config=T.PLOTLY_CONFIG)
        with m2:
            st.markdown("**Calibration of LightGBM (b) by speed (test set, risk groups)**")
            if len(cal):
                st.plotly_chart(C.calibration(cal), width="stretch", config=T.PLOTLY_CONFIG)
            st.caption("Each point is a group of test moves with similar predicted risk. On the diagonal, predicted "
                       "risk equals the observed blunder rate. The raw booster was already well calibrated; isotonic "
                       "calibration keeps it there.")
    elif bm:
        st.info("reports/model_metrics.json not found: only the logistic baselines in reports/baseline_metrics.json are available.")
    else:
        st.info("No model metrics found yet.")

    # ---------- SHAP ----------
    st.markdown("### What drives the model (SHAP)")
    c1, c2 = st.columns([6, 5], gap="large")
    with c1:
        imp = global_importance()
        st.plotly_chart(C.global_importance(imp), width="stretch", config=T.PLOTLY_CONFIG)
        src = "the placeholder model" if getattr(model, "is_mock", False) else "the stored SHAP values of LightGBM (b)"
        st.caption(f"Mean |SHAP| over the {len(moves):,} moves of the {len(games)} bundled games, from {src} "
                   "(log-odds of the raw booster).")
    with c2:
        st.markdown(
            '<div class="br-card"><h4>How to read it</h4><span class="br-muted">Each bar is the average absolute SHAP value '
            'of a feature: how far it moves a single prediction away from the model baseline, in log-odds. It measures '
            'influence, not direction. Use the beeswarm and the per-move waterfalls for direction.</span></div>'
            '<div class="br-card"><h4>Correlated features</h4><span class="br-muted">The engine eval dominates, followed by '
            'the move number and the win chance. The clock is spread across several correlated features (share of base '
            'time left, clock left, opponent clock, clock difference), so read them together. With correlated features, '
            'SHAP splits credit between them somewhat arbitrarily, so single-feature SHAP is not a causal effect.</span></div>',
            unsafe_allow_html=True)
    _figure_tabs([("Importance", "shap_importance.png"), ("Beeswarm", "shap_beeswarm.png"),
                  ("Dependence", "shap_dependence.png")])

    # ---------- robustness ----------
    st.markdown("### Robustness: is the clock effect real?")
    r1, r2 = st.columns([6, 5], gap="large")
    with r1:
        if CLOCK_EFFECT.exists():
            st.plotly_chart(C.clock_effect(pd.read_csv(CLOCK_EFFECT)), width="stretch", config=T.PLOTLY_CONFIG)
            st.caption("Blunder rate with under 30 s on the clock divided by the rate with over 2 minutes, within each phase. "
                       "Error bars are 95% game-bootstrap CIs (500 resamples).")
    with r2:
        rob = _load_json(REPORTS / "robustness_model.json")
        txt = ""
        if rob:
            b = rob["models"].get("b_plus_board_eval", {})
            lg = b.get("lightgbm", {}).get("balanced_0.2_0.8", {})
            lo = b.get("baseline_logistic", {}).get("balanced_0.2_0.8", {})
            if lg and lo:
                txt = (f"<li>On balanced positions, LightGBM (b) keeps its lead: AP {lg['average_precision']:.3f} vs "
                       f"{lo['average_precision']:.3f} for the logistic baseline (base rate {rob['base_rate_balanced']:.1%}).</li>")
        st.markdown(
            '<div class="br-card"><h4>What the checks show</h4><ul class="br-muted">'
            '<li><b>Middlegame:</b> under 30 s the blunder rate is about 1.6× the rate with over 2 minutes, and about '
            '2.1× in balanced positions (13.6% vs 6.6%).</li>'
            '<li><b>Endgame:</b> the effect is modest (about 1.3×).</li>'
            '<li><b>Opening:</b> it cannot be tested, because almost no opening moves are played with under 30 s.</li>'
            '<li>Restricting to balanced positions (win chance 20-80%) removes the saturation of the target, and the '
            'effect does not shrink.</li>' + txt +
            '<li>These are associations in analysed games, not proof that time pressure causes blunders.</li></ul></div>',
            unsafe_allow_html=True)
    _figure_tabs([("Robustness rates", "robustness_rates.png"), ("By rating", "blunder_by_rating.png"),
                  ("By clock", "blunder_by_clock.png"), ("Clock × phase", "clock_by_phase.png"),
                  ("By phase", "blunder_by_phase.png")])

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
        '<li><b>Saturation:</b> a move cannot lose 20 points of win chance when the game is already decided, so risk '
        'is near zero in lost positions by construction.</li>'
        '<li><b>Associations, not causes:</b> SHAP explains the model, not the player.</li>'
        '<li><b>Two scales:</b> SHAP adds up in log-odds of the raw booster. The risk shown is the calibrated '
        f'probability (mean {average_risk():.1%} over the sample moves), so the two can differ by a few points on a single move.</li>'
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
            "- **SHAP**: additive attribution of one prediction (in log-odds) to each feature, relative to the model "
            "baseline (the mean log-odds).")
