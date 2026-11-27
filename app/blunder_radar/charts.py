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
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)

    for side, colour, sym in (("white", T.BOARD_LIGHT, "circle"), ("black", T.MUTED, "circle-open")):
        s = d[d.side == side]
        fig.add_trace(go.Scatter(
            x=s.ply, y=s.risk, mode="lines+markers", name=f"{side.title()} to move",
            line=dict(color=colour, width=1.6, shape="spline", smoothing=0.4), marker=dict(size=5, symbol=sym, color=colour),
            customdata=np.stack([s.move_label, s.clock_start], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>Risk %{y:.1%}<br>Clock %{customdata[1]:.0f}s<extra></extra>",
        ), row=1, col=1)

    bl = d[d.target_blunder == 1]
    fig.add_trace(go.Scatter(
        x=bl.ply, y=bl.risk, mode="markers", name="Actual blunder",
        marker=dict(size=13, color=T.DANGER, line=dict(color=T.TEXT, width=1.5), symbol="circle"),
        customdata=np.stack([bl.move_label, bl.target_drop], axis=-1) if len(bl) else None,
        hovertemplate="<b>%{customdata[0]}??</b><br>Risk %{y:.1%}<br>Win chance lost %{customdata[1]:.0%}<extra></extra>",
    ), row=1, col=1)
    fig.add_hline(y=base_rate, line=dict(color=T.GREEN, dash="dot", width=1.2), row=1, col=1,
                  annotation_text=f"average move {base_rate:.1%}", annotation_position="top left",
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
    _pct_axis(fig, row=1, col=1, range=[0, ymax], title_text="Blunder risk")
    _pct_axis(fig, row=2, col=1, range=[0, 1], dtick=0.5, title_text="White win")
    fig.update_yaxes(showgrid=False, row=2, col=1)
    fig.update_xaxes(range=[0.5, n_plies + 0.5], row=1, col=1)
    fig.update_xaxes(title_text="Ply (half-move)", row=2, col=1)
    fig.update_layout(height=380, margin=dict(l=12, r=12, t=36, b=12), hovermode="closest",
                      legend=dict(y=1.08, x=0, orientation="h"))
    return fig


def shap_waterfall(row: pd.DataFrame, base_value: float, max_features: int = 9, title: str | None = None,
                   height: int | None = None, final_prob: float | None = None) -> go.Figure:
    """Horizontal SHAP waterfall in log-odds; red pushes the risk up, green pushes it down."""
    row = row.copy()
    top = row.head(max_features)
    rest = row.iloc[max_features:]
    labels = list(top.label)
    vals = list(top.shap)
    if len(rest):
        labels.append(f"{len(rest)} other features")
        vals.append(float(rest.shap.sum()))
    final = base_value + float(row.shap.sum())
    p0, p1 = 1 / (1 + np.exp(-base_value)), 1 / (1 + np.exp(-final))
    if final_prob is not None:   # e.g. a calibrated risk: label the end bar with what the risk card shows
        p1 = float(final_prob)
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels + ["This move"], x=vals + [0], measure=["relative"] * len(vals) + ["total"],
        base=base_value, text=[f"{v:+.2f}" for v in vals] + [f"{p1:.1%}"], textposition="outside",
        textfont=dict(color=T.TEXT, size=12),
        increasing=dict(marker=dict(color=T.DANGER)), decreasing=dict(marker=dict(color=T.GREEN)),
        totals=dict(marker=dict(color=T.risk_band(p1)[1])),
        connector=dict(line=dict(color=T.GRID, width=1, dash="dot")),
        hovertemplate="%{y}<br>%{x:+.3f} log-odds<extra></extra>",
    ))
    fig.add_vline(x=base_value, line=dict(color=T.MUTED, width=1, dash="dash"))
    fig.add_annotation(x=base_value, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"baseline {p0:.1%}", font=dict(color=T.MUTED, size=11))
    xs = base_value + np.cumsum([0] + vals)
    lo, hi = float(min(xs.min(), final)), float(max(xs.max(), final))
    pad = max(0.3, (hi - lo) * 0.22)
    fig.update_xaxes(range=[lo - pad, hi + pad], title_text="Log-odds of a blunder (SHAP contributions)", zeroline=False)
    fig.update_yaxes(automargin=True, autorange="reversed", tickfont=dict(color=T.TEXT, size=12))
    fig.update_layout(height=height or max(320, 36 * (len(labels) + 1) + 90), showlegend=False,
                      title=title or None, margin=dict(l=12, r=24, t=62 if title else 30, b=12))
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
        mode="gauge+number+delta", value=risk * 100,
        number=dict(suffix="%", valueformat=".1f", font=dict(size=40, color=colour, family=T.FONT)),
        delta=dict(reference=base_rate * 100, valueformat=".1f", suffix=" pts vs avg", position="bottom",
                   increasing=dict(color=T.DANGER), decreasing=dict(color=T.GREEN), font=dict(size=15)),
        gauge=dict(axis=dict(range=[0, 30], ticksuffix="%", tickcolor=T.MUTED, tickfont=dict(color=T.MUTED)),
                   bar=dict(color=colour, thickness=0.28), bgcolor=T.PANEL_2, borderwidth=0, steps=steps,
                   threshold=dict(line=dict(color=T.TEXT, width=3), thickness=0.85, value=base_rate * 100)),
        title=dict(text=f"<b>{label} risk</b><br><span style='font-size:12px;color:{T.MUTED}'>white tick = average move ({base_rate:.1%})</span>",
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


def model_comparison(rows: pd.DataFrame, base_rate: float) -> go.Figure:
    """rows: model, speed, average_precision, placeholder(bool)."""
    fig = go.Figure()
    palette = {"Logistic (a) rating + clock": T.MUTED, "Logistic (b) + board + eval": T.BLUE, "LightGBM": T.GREEN}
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


def calibration(cal: pd.DataFrame) -> go.Figure:
    """cal: model, speed, mean_pred, observed_rate, placeholder."""
    speeds = sorted(cal.speed.unique())
    fig = make_subplots(rows=1, cols=len(speeds), subplot_titles=[s.title() for s in speeds], shared_yaxes=True,
                        horizontal_spacing=0.06)
    palette = {"Logistic (a) rating + clock": T.MUTED, "Logistic (b) + board + eval": T.BLUE, "LightGBM": T.GREEN}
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
