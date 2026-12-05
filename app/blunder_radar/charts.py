"""Plotly figures, all styled with the Blunder Radar template."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import theme as T


def _pct_axis(fig, row=None, col=None, **kw):
    fig.update_yaxes(tickformat=".0%", row=row, col=col, **kw)


def risk_timeline(g_moves: pd.DataFrame, current_ply: int, base_rate: float, n_plies: int) -> go.Figure:
    """Blunder risk per move (top) and White's win chance (bottom), real blunders marked in red."""
    d = g_moves.sort_values("ply")
    d = d.assign(move_label=[f"{(p + 1) // 2}{'.' if s == 'white' else '...'} {san}" for p, s, san in zip(d.ply, d.side, d.san)],
                 wc_white=np.where(d.side == "white", d.win_chance_start, 1 - d.win_chance_start))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.11)

    for side, colour, sym in (("white", T.BOARD_LIGHT, "circle"), ("black", T.MUTED, "circle-open")):
        s = d[d.side == side]
        fig.add_trace(go.Scatter(
            x=s.ply, y=s.risk, mode="lines+markers", name=f"{side.title()} to move",
            line=dict(color=colour, width=1.6, shape="spline", smoothing=0.4), marker=dict(size=5, symbol=sym, color=colour),
            customdata=np.stack([s.move_label, s.clock_start.map(lambda c: f"{c:.0f}"), s.risk.map(T.fmt_risk)], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>Risk %{customdata[2]}<br>Clock %{customdata[1]}s<extra></extra>",
        ), row=1, col=1)

    bl = d[d.target_blunder == 1]
    fig.add_trace(go.Scatter(
        x=bl.ply, y=bl.risk, mode="markers", name="Actual blunder",
        marker=dict(size=13, color=T.DANGER, line=dict(color=T.TEXT, width=1.5), symbol="circle"),
        customdata=np.stack([bl.move_label, bl.target_drop.map(lambda v: f"{v:.0%}"), bl.risk.map(T.fmt_risk)], axis=-1)
        if len(bl) else None,
        hovertemplate="<b>%{customdata[0]}??</b><br>Risk %{customdata[2]}<br>Win chance lost %{customdata[1]}<extra></extra>",
    ), row=1, col=1)
    fig.add_hline(y=base_rate, line=dict(color=T.GREEN, dash="dot", width=1.2), row=1, col=1,
                  annotation_text=f"average predicted risk {base_rate:.1%}", annotation_position="top left",
                  annotation_font=dict(color=T.GREEN, size=11))

    # win chance area (White view)
    fig.add_shape(type="rect", xref="x2 domain", yref="y2", x0=0, x1=1, y0=0, y1=1, fillcolor="#1B1A18",
                  line=dict(width=0), layer="below")
    fig.add_trace(go.Scatter(x=d.ply, y=d.wc_white, mode="lines", line=dict(color=T.BOARD_LIGHT, width=1), fill="tozeroy",
                             fillcolor="rgba(238,238,210,.85)", name="White win chance", showlegend=False,
                             hovertemplate="White win chance %{y:.0%}<extra></extra>"), row=2, col=1)
    fig.add_hline(y=0.5, line=dict(color=T.GRID, width=1), row=2, col=1)
    for p in bl.ply:
        fig.add_vline(x=p, line=dict(color=T.DANGER, width=1, dash="dot"), row=2, col=1)

    fig.add_vline(x=current_ply, line=dict(color=T.GREEN, width=2))
    ymax = max(0.12, float(d.risk.max()) * 1.15) if len(d) else 0.2
    _pct_axis(fig, row=1, col=1, range=[0, ymax], title_text="Blunder risk", title_font=dict(size=11))
    _pct_axis(fig, row=2, col=1, range=[0, 1], dtick=0.5, title_text="White win", title_font=dict(size=10))
    fig.update_yaxes(showgrid=False, row=2, col=1)
    fig.update_xaxes(range=[0.5, n_plies + 0.5], row=1, col=1)
    fig.update_xaxes(title_text="Ply (half-move)", row=2, col=1)
    fig.update_layout(height=252, margin=dict(l=12, r=12, t=29, b=12), hovermode="closest",
                      legend=dict(y=1.05, x=0, orientation="h"))
    return fig


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-5), 1 - 1e-5)
    return float(np.log(p / (1 - p)))


def _fmt_pct(p: float) -> str:
    return f"{p * 100:.2g}%"   # 0.5%, 2%, 10%, 0.02%


RISK_TICKS = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]


def shap_waterfall(row: pd.DataFrame, base_value: float, max_features: int = 9, title: str | None = None,
                   height: int | None = None, calibrated: float | None = None) -> go.Figure:
    """SHAP waterfall on the log-odds scale of the raw (uncalibrated) model, with the axis labelled as risk %.

    Bars start at the model baseline (expected log-odds) and add up to the raw prediction, drawn as a marker + line.
    If a calibrated risk is given and differs from the raw one by more than 1 point, it is drawn as a second marker."""
    top = row.head(max_features)
    rest = row.iloc[max_features:]
    labels, vals = list(top.label), list(top.shap)
    if len(rest):
        labels.append(f"{len(rest)} other features")
        vals.append(float(rest.shap.sum()))
    final = base_value + float(row.shap.sum())
    p0, p_raw = 1 / (1 + np.exp(-base_value)), 1 / (1 + np.exp(-final))
    end_row = "Prediction"
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels, x=vals, measure=["relative"] * len(vals), base=base_value,
        text=[f"{v:+.2f}" for v in vals], textposition="outside", textfont=dict(color=T.TEXT, size=12),
        increasing=dict(marker=dict(color=T.DANGER)), decreasing=dict(marker=dict(color=T.GREEN)),
        connector=dict(line=dict(color=T.GRID, width=1, dash="dot")),
        hovertemplate="%{y}<br>%{x:+.3f} log-odds<extra></extra>",
    ))
    band_col = T.risk_band(p_raw)[1]
    fig.add_trace(go.Scatter(
        x=[final], y=[end_row], mode="markers+text", marker=dict(symbol="diamond", size=16, color=band_col,
                                                                  line=dict(color=T.TEXT, width=1.5)),
        text=[f"raw model {_fmt_pct(p_raw) if p_raw < 0.01 else f'{p_raw:.1%}'}"], textposition="middle right", cliponaxis=False,
        textfont=dict(color=T.TEXT, size=12), hovertemplate=f"Raw model prediction {p_raw:.2%}<extra></extra>"))
    xs = [base_value, final] + list(base_value + np.cumsum(vals))
    if calibrated is not None and abs(float(calibrated) - p_raw) > 0.01:
        xc = _logit(calibrated)
        xs.append(xc)
        fig.add_trace(go.Scatter(
            x=[xc], y=[end_row], mode="markers+text", marker=dict(symbol="circle-open", size=15, color=T.TEXT,
                                                                   line=dict(width=2.5)),
            text=[f"calibrated {T.fmt_risk(calibrated)}"], textposition="middle left", textfont=dict(color=T.MUTED, size=12),
            hovertemplate=f"Calibrated risk {T.fmt_risk(calibrated)} (risk card)<extra></extra>"))
    # drawn below the bars so the "+0.10" value labels stay readable where they meet the prediction line
    fig.add_vline(x=final, line=dict(color=band_col, width=2), layer="below")
    fig.add_vline(x=base_value, line=dict(color=T.MUTED, width=1, dash="dash"), layer="below")
    fig.add_annotation(x=base_value, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"model baseline (log-odds) = {_fmt_pct(p0) if p0 < 0.01 else f'{p0:.1%}'}",
                       font=dict(color=T.MUTED, size=11))
    lo, hi = float(min(xs)), float(max(xs))
    pad = max(0.35, (hi - lo) * 0.2)
    rng = [lo - pad, hi + pad * 1.6]
    ticks = [t for t in RISK_TICKS if rng[0] <= _logit(t) <= rng[1]]
    while len(ticks) > 7:
        ticks = ticks[::2]
    fig.update_xaxes(range=rng, tickvals=[_logit(t) for t in ticks], ticktext=[_fmt_pct(t) for t in ticks],
                     title_text="Blunder risk of the raw model (log-odds scale)", zeroline=False)
    fig.update_yaxes(automargin=True, autorange="reversed", tickfont=dict(color=T.TEXT, size=12),
                     categoryorder="array", categoryarray=labels + [end_row])
    fig.update_layout(height=height or max(320, 36 * (len(labels) + 1) + 90), showlegend=False,
                      title=title or None, margin=dict(l=12, r=48, t=62 if title else 30, b=12))
    return fig


def risk_gauge(risk: float, base_rate: float) -> go.Figure:
    label, colour = T.risk_band(risk)
    steps, lo = [], 0.0
    for hi, _, c in T.RISK_BANDS:
        steps.append(dict(range=[lo * 100, min(hi, 0.3) * 100], color=_alpha(c, 0.18)))
        lo = hi
        if hi >= 0.3:
            break
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=max(risk, 0.001) * 100,   # below 0.1% the number reads "<0.1%"
        number=dict(prefix="<" if risk < 0.001 else "", suffix="%", valueformat=".1f", font=dict(size=40, color=colour, family=T.FONT)),
        delta=dict(reference=base_rate * 100, valueformat=".1f", suffix=" pts vs avg", position="bottom",
                   increasing=dict(color=T.DANGER), decreasing=dict(color=T.GREEN), font=dict(size=15)),
        gauge=dict(axis=dict(range=[0, 30], ticksuffix="%", tickcolor=T.MUTED, tickfont=dict(color=T.MUTED)),
                   bar=dict(color=colour, thickness=0.28), bgcolor=T.PANEL_2, borderwidth=0, steps=steps,
                   threshold=dict(line=dict(color=T.TEXT, width=3), thickness=0.85, value=base_rate * 100)),
        title=dict(text=f"<b>{label} risk</b><br><span style='font-size:12px;color:{T.MUTED}'>white tick = average predicted risk ({base_rate:.1%})</span>",
                   font=dict(size=17, color=colour)),
    ))
    fig.update_layout(height=330, margin=dict(l=44, r=50, t=86, b=10))
    return fig


def _alpha(hex_colour: str, a: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"


def global_importance(imp: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=imp.mean_abs_shap, y=imp.label, orientation="h", marker=dict(color=T.GREEN),
        text=[f"{v:.3f}" for v in imp.mean_abs_shap], textposition="outside", textfont=dict(color=T.MUTED, size=11),
        hovertemplate="%{y}<br>mean |SHAP| %{x:.3f} log-odds<extra></extra>",
    ))
    fig.update_xaxes(title_text="Mean |SHAP| (log-odds)", range=[0, imp.mean_abs_shap.max() * 1.18])
    fig.update_yaxes(tickfont=dict(color=T.TEXT))
    fig.update_layout(height=max(360, 30 * len(imp) + 60), showlegend=False, margin=dict(l=12, r=12, t=18, b=12))
    return fig


PALETTE = {"Logistic (a)": "#8A8784", "Logistic (b)": T.BLUE, "LightGBM (a)": "#4E7A2F", "LightGBM (b)": T.GREEN,
           "LightGBM (b), raw": T.WARNING}
palette = PALETTE


def model_comparison(rows: pd.DataFrame, base_rate: float) -> go.Figure:
    """rows: model, speed, average_precision, placeholder(bool)."""
    fig = go.Figure()
    for model, d in rows.groupby("model", sort=False):
        ph = bool(d.placeholder.iloc[0])
        fig.add_trace(go.Bar(
            x=d.speed.str.title(), y=d.average_precision, name=model + (" (placeholder)" if ph else ""),
            marker=dict(color=palette.get(model, T.WARNING), pattern=dict(shape="/" if ph else "", fgcolor=T.PANEL),
                        opacity=0.55 if ph else 1.0),
            text=[f"{v:.3f}" for v in d.average_precision], textposition="outside", textfont=dict(color=T.TEXT),
            hovertemplate=f"<b>{model}</b><br>%{{x}}: AP %{{y:.3f}}<extra></extra>",
        ))
    speeds = list(rows.speed.str.title().unique())
    fig.add_trace(go.Scatter(x=speeds, y=[base_rate] * len(speeds), mode="lines", name=f"Chance level ({base_rate:.1%})",
                             line=dict(color=T.DANGER, dash="dot", width=2, shape="hv"), hoverinfo="skip"))
    fig.update_yaxes(title_text="Average precision (test set)", range=[0, rows.average_precision.max() * 1.25])
    fig.update_layout(barmode="group", height=400, bargap=0.25, legend=dict(y=1.02, yanchor="bottom"),
                      margin=dict(l=16, r=16, t=80, b=16))
    return fig


def clock_effect(ce: pd.DataFrame) -> go.Figure:
    """Rate ratio (clock < 30 s vs > 2 min) by phase with 95% game-bootstrap CIs, all vs balanced positions."""
    fig = go.Figure()
    names = {"all": "All positions", "balanced_0.2_0.8": "Balanced (win chance 20-80%)"}
    cols = {"all": T.MUTED, "balanced_0.2_0.8": T.GREEN}
    for sub, d in ce.groupby("subset", sort=False):
        fig.add_trace(go.Bar(
            x=d.phase.str.title(), y=d.rate_ratio, name=names.get(sub, sub), marker=dict(color=cols.get(sub, T.BLUE)),
            error_y=dict(type="data", symmetric=False, array=d.ratio_boot_high - d.rate_ratio,
                         arrayminus=d.rate_ratio - d.ratio_boot_low, color=T.TEXT, thickness=1.5, width=5),
            text=[f"{v:.2f}×" for v in d.rate_ratio], textposition="outside", textfont=dict(color=T.TEXT),
            customdata=np.stack([d.rate_under_30s, d.rate_over_2min, d.n_under_30s], axis=-1),
            hovertemplate="<b>%{x}</b><br>&lt;30 s: %{customdata[0]:.1%} (n=%{customdata[2]:,.0f})<br>"
                          "&gt;2 min: %{customdata[1]:.1%}<br>ratio %{y:.2f}<extra></extra>"))
    fig.add_hline(y=1, line=dict(color=T.DANGER, dash="dot"), annotation_text="no clock effect",
                  annotation_position="top left", annotation_font=dict(color=T.DANGER, size=11))
    fig.update_yaxes(title_text="Blunder rate ratio: clock < 30 s vs > 2 min", range=[0, float(ce.ratio_boot_high.max()) * 1.2])
    fig.update_layout(barmode="group", height=380, legend=dict(y=1.02, yanchor="bottom"), margin=dict(l=16, r=16, t=60, b=16))
    return fig


def calibration(cal: pd.DataFrame) -> go.Figure:
    """cal: model, speed, mean_pred, observed_rate, placeholder."""
    speeds = sorted(cal.speed.unique())
    fig = make_subplots(rows=1, cols=len(speeds), subplot_titles=[s.title() for s in speeds], shared_yaxes=True,
                        horizontal_spacing=0.06)
    for j, s in enumerate(speeds, start=1):
        for model, d in cal[cal.speed == s].groupby("model", sort=False):
            ph = bool(d.placeholder.iloc[0])
            fig.add_trace(go.Scatter(
                x=d.mean_pred, y=d.observed_rate, mode="lines+markers", name=model + (" (placeholder)" if ph else ""),
                line=dict(color=palette.get(model, T.WARNING), width=2, dash="dash" if ph else "solid"),
                marker=dict(size=7), legendgroup=model, showlegend=(j == 1),
                hovertemplate=f"<b>{model}</b><br>predicted %{{x:.1%}}<br>observed %{{y:.1%}}<extra></extra>",
            ), row=1, col=j)
        dmax = float(cal.mean_pred.max()) * 1.05
        fig.add_trace(go.Scatter(x=[0, dmax], y=[0, dmax], mode="lines", line=dict(color=T.GRID, dash="dot"),
                                 name="perfect calibration", showlegend=(j == 1), hoverinfo="skip"), row=1, col=j)
        fig.update_xaxes(title_text="Mean predicted risk (decile)", tickformat=".0%", row=1, col=j)
    fig.update_yaxes(tickformat=".0%", range=[0, float(cal.observed_rate.max()) * 1.35])
    fig.update_yaxes(title_text="Observed blunder rate", row=1, col=1)
    fig.update_annotations(font=dict(color=T.TEXT, size=14))
    fig.update_layout(height=400, legend=dict(y=1.14))
    return fig


# ---------- Key findings ----------
CLOCK_ORDER = [">5min", "2-5min", "1-2min", "30-60s", "10-30s", "<10s"]   # more time pressure to the right
PHASE_COLOURS = {"opening": T.BLUE, "middlegame": "#F48A35", "endgame": T.GREEN}


def clock_by_phase(d: pd.DataFrame) -> go.Figure:
    """Blunder rate by clock bucket, one line per phase, 95% game-bootstrap CIs (tableau/clock_by_phase.csv, one subset)."""
    fig = go.Figure()
    for phase in ("opening", "middlegame", "endgame"):
        s = d[d.phase == phase].set_index("clock_bucket").reindex(CLOCK_ORDER).dropna(subset=["rate"])
        fig.add_trace(go.Scatter(
            x=s.index, y=s.rate, mode="lines+markers", name=phase.title(),
            line=dict(color=PHASE_COLOURS[phase], width=3 if phase == "middlegame" else 2),
            marker=dict(size=8 if phase == "middlegame" else 6),
            error_y=dict(type="data", symmetric=False, array=s.boot_game_high - s.rate, arrayminus=s.rate - s.boot_game_low,
                         color=PHASE_COLOURS[phase], thickness=1.2, width=4),
            customdata=np.stack([s["count"], s.boot_game_low, s.boot_game_high], axis=-1),
            hovertemplate=f"<b>{phase.title()}</b>, clock %{{x}}<br>blunder rate %{{y:.1%}}"
                          "<br>95% CI %{customdata[1]:.1%} to %{customdata[2]:.1%}<br>n = %{customdata[0]:,.0f} moves<extra></extra>"))
    fig.update_xaxes(title_text="Clock left at the start of the turn  →  more time pressure", categoryorder="array",
                     categoryarray=CLOCK_ORDER)
    _pct_axis(fig, title_text="Blunder rate", rangemode="tozero")
    fig.update_layout(height=330, legend=dict(y=1.02, yanchor="bottom", orientation="h", x=0),
                      margin=dict(l=12, r=12, t=40, b=12), hovermode="closest")
    return fig


def rating_curve(d: pd.DataFrame) -> go.Figure:
    """Blunder rate by rating band with 95% CIs (tableau/by_rating_band.csv)."""
    fig = go.Figure(go.Scatter(
        x=d.rating_band, y=d.rate, mode="lines+markers", line=dict(color=T.GREEN, width=2.5), marker=dict(size=7),
        error_y=dict(type="data", symmetric=False, array=d.ci_high - d.rate, arrayminus=d.rate - d.ci_low,
                     color=T.GREEN, thickness=1.2, width=4),
        customdata=d["count"], hovertemplate="<b>%{x}</b><br>blunder rate %{y:.1%}<br>n = %{customdata:,.0f} moves<extra></extra>"))
    fig.update_xaxes(title_text="Rating of the player to move", tickangle=-40)
    _pct_axis(fig, title_text="Blunder rate", rangemode="tozero")
    fig.update_layout(height=330, showlegend=False, margin=dict(l=12, r=12, t=40, b=12))
    return fig


def ap_bars(rows: pd.DataFrame, base_rate: float) -> go.Figure:
    """rows: label, average_precision, colour. Bars annotated with the lift over the constant base rate."""
    fig = go.Figure(go.Bar(
        x=rows.label, y=rows.average_precision, marker=dict(color=rows.colour),
        text=[f"AP {v:.3f}<br><b>{v / base_rate:.1f}× chance</b>" for v in rows.average_precision],
        textposition="outside", textfont=dict(color=T.TEXT, size=13),
        hovertemplate="<b>%{x}</b><br>average precision %{y:.3f}<extra></extra>"))
    fig.update_yaxes(title_text="Average precision (held-out test games)", range=[0, rows.average_precision.max() * 1.35])
    fig.update_layout(height=330, showlegend=False, bargap=0.45, margin=dict(l=12, r=12, t=20, b=12))
    return fig
