"""Palette, Plotly template and custom CSS for Blunder Radar."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG = "#312E2B"
PANEL = "#262421"
PANEL_2 = "#3C3A37"
GRID = "#45423E"
BOARD_DARK = "#769656"
BOARD_LIGHT = "#EEEED2"
GREEN = "#81B64C"
GREEN_HOVER = "#A3D160"
TEXT = "#FFFFFF"
MUTED = "#BABABA"
DANGER = "#FA412D"
WARNING = "#F7C631"
BLUE = "#5D9FD6"        # secondary series (e.g. second model / rapid)

FONT = "'Montserrat', 'Segoe UI', Helvetica, Arial, sans-serif"

# Risk bands (absolute probability of a blunder on this move).
RISK_BANDS = [(0.03, "Low", GREEN), (0.06, "Moderate", WARNING), (0.12, "High", "#F48A35"), (1.01, "Very high", DANGER)]


def fmt_risk(p: float) -> str:
    """Risk as a percentage; never prints 0.0%."""
    return "<0.1%" if float(p) < 0.001 else f"{float(p):.1%}"


def fmt_mult(x: float) -> str:
    """Multiple of a reference (e.g. the average move); never prints 0.0×."""
    return "<0.1×" if float(x) < 0.1 else f"{float(x):.1f}×"


def risk_band(p: float):
    for hi, label, colour in RISK_BANDS:
        if p < hi:
            return label, colour
    return RISK_BANDS[-1][1], RISK_BANDS[-1][2]


def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(family=FONT, color=MUTED, size=13),
        title=dict(font=dict(family=FONT, color=TEXT, size=16), x=0, xanchor="left"),
        colorway=[GREEN, BLUE, WARNING, DANGER, "#B07CD8", MUTED],
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID, title_font=dict(color=MUTED)),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID, title_font=dict(color=MUTED)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED), orientation="h", y=1.02, yanchor="bottom", x=0),
        hoverlabel=dict(bgcolor=BG, bordercolor=PANEL_2, font=dict(family=FONT, color=TEXT)),
        margin=dict(l=16, r=16, t=48, b=16),
    )
    return t


pio.templates["blunder_radar"] = _template()
pio.templates.default = "blunder_radar"

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@500;600;700;800&display=swap');

html, body, [class*="css"] {{ font-family: {FONT}; }}
h1, h2, h3, h4 {{ font-family: {FONT} !important; font-weight: 800 !important; letter-spacing: -0.01em; color: {TEXT}; }}
.block-container {{ padding: 1.1rem 1.4rem 2rem 1.4rem !important; max-width: none !important; }}

/* Buttons: chess.com-like chunky green */
.stButton > button, .stDownloadButton > button {{
    background: {PANEL_2}; color: {TEXT}; border: none; border-radius: 10px; font-weight: 700;
    box-shadow: 0 3px 0 0 #1B1A18; transition: background .12s ease, transform .06s ease;
}}
.stButton > button:hover {{ background: #4A4744; color: {TEXT}; }}
.stButton > button:active {{ transform: translateY(2px); box-shadow: 0 1px 0 0 #1B1A18; }}
.stButton > button[kind="primary"] {{ background: {GREEN}; box-shadow: 0 4px 0 0 #45753C; color: {TEXT}; }}
.stButton > button[kind="primary"]:hover {{ background: {GREEN_HOVER}; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ border-right: 1px solid {PANEL_2}; }}
[data-testid="stSidebarNav"] a span {{ font-weight: 600; }}
[data-testid="stSidebarHeader"] img, [data-testid="stHeaderLogo"] {{ height: 2.4rem !important; max-width: 15rem; }}

/* Plotly + containers as rounded cards */
[data-testid="stPlotlyChart"] {{ background: {PANEL}; border-radius: 14px; padding: 6px 4px; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 14px; }}

/* Custom components */
.br-brand {{ display:flex; align-items:center; gap:.6rem; margin-bottom:.25rem; }}
.br-brand .logo {{ width:38px; height:38px; }}
.br-brand .name {{ font-weight:800; font-size:1.35rem; color:{TEXT}; letter-spacing:-0.02em; }}
.br-brand .name span {{ color:{GREEN}; }}
.br-tag {{ color:{MUTED}; font-size:.85rem; margin-bottom:1rem; }}

.br-hero h1 {{ margin-bottom: .15rem; }}
.br-hero p {{ color:{MUTED}; font-size:1.02rem; margin-top:0; max-width: 60rem; }}

.br-card {{ background:{PANEL}; border-radius:14px; padding:1rem 1.15rem; margin-bottom: .9rem; }}
.br-card h4 {{ margin:0 0 .5rem 0; font-size:1rem; }}
.br-muted {{ color:{MUTED}; }}
.br-small {{ font-size:.82rem; color:{MUTED}; }}

.br-kpi {{ background:{PANEL}; border-radius:14px; padding:.9rem 1.1rem; height:100%; }}
.br-kpi .label {{ color:{MUTED}; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }}
.br-kpi .value {{ color:{TEXT}; font-size:1.7rem; font-weight:800; line-height:1.2; }}
.br-kpi .sub {{ color:{MUTED}; font-size:.82rem; }}

.br-pill {{ display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.78rem; font-weight:700;
           background:{PANEL_2}; color:{TEXT}; margin-right:.35rem; margin-bottom:.25rem; }}
.br-pill.green {{ background: rgba(129,182,76,.18); color:{GREEN_HOVER}; }}
.br-pill.warn {{ background: rgba(247,198,49,.16); color:{WARNING}; }}
.br-pill.danger {{ background: rgba(250,65,45,.16); color:#FF7A6B; }}

.br-player {{ display:flex; align-items:center; justify-content:space-between; background:{PANEL};
             border-radius:10px; padding:.55rem .8rem; margin:.35rem 0; }}
.br-player .who {{ display:flex; align-items:center; gap:.55rem; font-weight:700; color:{TEXT}; }}
.br-player .who .elo {{ color:{MUTED}; font-weight:600; }}
.br-player .avatar {{ width:28px; height:28px; border-radius:6px; display:flex; align-items:center; justify-content:center;
                     font-size:1.1rem; }}
.br-player .avatar.w {{ background:{BOARD_LIGHT}; color:#312E2B; }}
.br-player .avatar.b {{ background:#1B1A18; color:{TEXT}; }}
.br-clock {{ font-family: 'Roboto Mono', Consolas, monospace; font-weight:700; font-size:1.25rem; padding:.2rem .7rem;
            border-radius:8px; background:{PANEL_2}; color:{MUTED}; min-width:5.2rem; text-align:right; }}
.br-clock.active {{ background:{BOARD_LIGHT}; color:#1B1A18; }}
.br-clock.low {{ background:{DANGER}; color:{TEXT}; }}

.br-board {{ display:flex; gap:10px; align-items:stretch; }}
.br-board svg {{ width:100%; height:auto; border-radius:6px; display:block; }}
.br-evalbar {{ width:22px; border-radius:6px; overflow:hidden; display:flex; flex-direction:column; background:#1B1A18;
              position:relative; }}
.br-evalbar .white {{ background:#FFFFFF; margin-top:auto; transition: height .25s ease; }}
.br-evalbar .lbl {{ position:absolute; left:0; right:0; text-align:center; font-size:.62rem; font-weight:800; }}

.br-moves {{ background:{PANEL}; border-radius:14px; padding:.4rem; max-height: 204px; overflow-y:auto; }}
.br-moves table {{ width:100%; border-collapse:collapse; font-size:.9rem; }}
.br-moves td {{ padding:.22rem .45rem; border-radius:6px; }}
.br-moves td.num {{ color:{MUTED}; width:2.4rem; text-align:right; padding-right:.6rem; }}
.br-moves tr:nth-child(odd) {{ background: rgba(255,255,255,.025); }}
.br-moves td.mv {{ color:{TEXT}; font-weight:600; white-space:nowrap; }}
.br-moves td.cur {{ background:{PANEL_2}; outline: 2px solid {GREEN}; }}
.br-moves .dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:.4rem; vertical-align:middle; }}
.br-moves .bl {{ color:#FF7A6B; font-weight:800; }}
.br-moves .na {{ color:#6E6B68; }}

.br-risk {{ background:{PANEL}; border-radius:14px; padding:1rem 1.15rem; }}
.br-risk .big {{ font-size:2.6rem; font-weight:800; line-height:1.05; }}
.br-risk .band {{ font-weight:800; font-size:.95rem; }}
.br-meter {{ height:10px; border-radius:999px; background:{PANEL_2}; overflow:hidden; margin:.6rem 0 .4rem 0; }}
.br-meter > div {{ height:100%; border-radius:999px; }}

.br-banner {{ border-left: 4px solid {WARNING}; background: rgba(247,198,49,.08); padding:.6rem .9rem; border-radius: 8px;
             color:{MUTED}; font-size:.86rem; margin-bottom: 1rem; }}
.br-banner b {{ color:{WARNING}; }}
.br-banner.ok {{ border-left-color:{GREEN}; background: rgba(129,182,76,.08); }}
.br-banner.ok b {{ color:{GREEN_HOVER}; }}

/* Compact page title with hover info */
.br-title {{ display:flex; align-items:center; gap:.6rem; margin:0 0 .35rem 0; }}
.br-title h2 {{ font-size:1.45rem !important; margin:0 !important; padding:0 !important; line-height:1.2; }}
.br-info {{ position:relative; display:inline-flex; align-items:center; justify-content:center; width:20px; height:20px;
           border-radius:50%; background:{PANEL_2}; color:{MUTED}; font-size:.75rem; font-weight:800; cursor:help; }}
.br-info .br-tip {{ display:none; position:absolute; left:28px; top:-6px; z-index:1000; width:min(460px, 70vw);
                   background:{PANEL}; color:{MUTED}; border:1px solid {PANEL_2}; border-radius:10px; padding:.6rem .8rem;
                   font-size:.82rem; font-weight:500; line-height:1.45; box-shadow:0 8px 24px rgba(0,0,0,.45); }}
.br-info:hover .br-tip {{ display:block; }}
.br-banner.thin {{ padding:.22rem .7rem; font-size:.78rem; margin:0 0 .4rem 0; white-space:nowrap; overflow:hidden;
                  text-overflow:ellipsis; border-left-width:3px; }}

/* Compact replay layout */
.br-gamebar {{ display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:.4rem .8rem;
              background:{PANEL}; border-radius:12px; padding:.45rem .8rem; margin-bottom:.2rem; }}
.br-gamebar .t {{ font-weight:800; color:{TEXT}; margin-right:.4rem; }}
.br-gamebar .br-pill {{ margin-bottom:0; }}
.br-left {{ max-width: 620px; }}
.br-left .br-player {{ padding:.32rem .6rem; margin:.25rem 0; }}
.br-left .br-clock {{ font-size:1.05rem; padding:.12rem .55rem; }}
.br-left .br-board {{ gap:8px; }}
.br-movehead {{ font-weight:800; font-size:1.25rem; color:{TEXT}; margin:.1rem 0 .35rem 0; }}
.br-section-title {{ color:{TEXT}; font-size:1.2rem; font-weight:800; line-height:1.4; padding:.3rem 0 .1rem; }}
.br-risk.compact {{ padding:.65rem .95rem; margin-bottom:.5rem; }}
.br-risk.compact .big {{ font-size:2.1rem; }}
.br-risk.compact .br-meter {{ margin:.4rem 0 .3rem 0; height:8px; }}
section.main [data-testid="stVerticalBlock"], [data-testid="stMain"] [data-testid="stVerticalBlock"] {{ gap:.55rem; }}

/* Sidebar footer: never clipped */
[data-testid="stSidebarContent"] {{ padding-bottom: 2.5rem; }}
[data-testid="stSidebarUserContent"] {{ padding: .5rem 1rem 2rem 1rem; }}
[data-testid="stSidebarHeader"] {{ padding: 1rem 1rem .5rem 1rem; }}
[data-testid="stSidebarNav"] {{ padding-left: .25rem; padding-right: .25rem; }}
/* buttons never truncate their label */
.stButton > button {{ white-space: nowrap; padding-left: .6rem; padding-right: .6rem; }}
.stButton > button p {{ white-space: nowrap; overflow: visible; text-overflow: clip; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ white-space: normal; overflow: visible; word-break: break-word; }}

/* Game replay layout: the left column is exactly as wide as the board (never under 440 px of board), the right column
   takes the rest, and the SHAP waterfall is as tall as the board so both columns end together. The page may scroll. */
:root {{ --br-left-w: clamp(480px, 34vw, 620px); }}
.st-key-replay_top > :is([data-testid="stLayoutWrapper"], div) > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {{
    flex:0 0 var(--br-left-w) !important; width:var(--br-left-w) !important; min-width:var(--br-left-w) !important; }}
.st-key-replay_top > :is([data-testid="stLayoutWrapper"], div) > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {{
    flex:1 1 0 !important; width:auto !important; min-width:0 !important; }}
.br-left {{ max-width:none; padding-bottom:1rem; }}   /* padding offsets the -1rem bottom margin of st.markdown */
.st-key-wf_box {{ flex:none !important; height: calc(var(--br-left-w) - 40px) !important; }}
.st-key-wf_box > div {{ flex:1 1 auto !important; min-height:0; height:100% !important; }}
.st-key-wf_box [data-testid="stFullScreenFrame"], .st-key-wf_box [data-testid="stPlotlyChart"] {{ height:100% !important; }}
.br-wftitle {{ color:{TEXT}; font-weight:700; font-size:1rem; display:flex; align-items:center; gap:.5rem; margin:.2rem 0 .45rem 0; line-height:1.3; }}
.br-wftitle .br-info .br-tip {{ left:auto; right:-10px; top:26px; font-weight:500; }}
.br-pill {{ white-space:nowrap; }}
.br-rv .top {{ white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

.br-nextmove {{ font-size:.9rem; font-weight:600; color:{MUTED}; margin-top:.05rem; }}
.br-nextmove b {{ color:{TEXT}; }}
.br-boardkey {{ font-size:.75rem; color:{MUTED}; margin:.15rem 0 0 30px; white-space:nowrap; }}
.br-boardkey .sq {{ display:inline-block; width:9px; height:9px; background:#F6F669; border-radius:2px; margin-right:.3rem; }}
.br-boardkey .ar {{ color:#F7A531; margin-right:.2rem; }}

a.br-lichess {{ color:{GREEN_HOVER} !important; font-weight:700; font-size:.82rem; text-decoration:none; white-space:nowrap; }}
a.br-lichess:hover {{ text-decoration:underline; }}
.st-key-rv_panel a.br-lichess {{ font-size:.74rem; }}

/* Playback controls: 44 px square icon buttons; "Next blunder" takes the rest of the row and wraps to its own
   row if the board column is too narrow, so its label is never truncated */
.st-key-replay_ctl {{ flex-wrap:wrap !important; gap:.5rem !important; }}
.st-key-replay_ctl [class*="st-key-ctl_"] {{ flex:0 0 44px !important; width:44px !important; }}
.st-key-replay_ctl [class*="st-key-ctl_"] button {{ width:44px !important; height:44px !important; min-width:44px !important;
    min-height:44px !important; padding:0 !important; display:flex; align-items:center; justify-content:center; }}
.st-key-replay_ctl [class*="st-key-ctl_"] [data-testid="stIconMaterial"] {{ font-size:1.45rem !important; margin:0 !important; }}
.st-key-replay_ctl .st-key-ctl_next_blunder {{ flex:1 0 9.5rem !important; width:auto !important; }}
.st-key-replay_ctl .st-key-ctl_next_blunder button {{ width:100% !important; height:44px !important; padding:0 .8rem !important; }}
.st-key-replay_ctl .st-key-ctl_next_blunder button p {{ white-space:nowrap; overflow:visible; }}

/* Key findings */
.br-q {{ display:flex; gap:.9rem; align-items:flex-start; margin:.1rem 0 .3rem 0; }}
.br-q .n {{ background:{GREEN}; color:{TEXT}; font-weight:800; border-radius:10px; padding:.3rem .6rem; font-size:1.05rem; }}
.br-q .q {{ color:{MUTED}; font-weight:700; font-size:.95rem; text-transform:uppercase; letter-spacing:.03em; }}
.br-q .a {{ color:{TEXT}; font-weight:700; font-size:1.25rem; line-height:1.35; max-width:72rem; }}
.br-mini {{ display:flex; flex-wrap:wrap; gap:.6rem .9rem; align-items:flex-start; }}
.br-mini .brd {{ flex:0 1 58%; min-width:180px; max-width:300px; }}
.br-mini .info {{ flex:1 1 130px; min-width:0; }}
.br-mini .brd svg {{ width:100%; height:auto; display:block; border-radius:6px; }}
.br-mini .mv {{ font-weight:800; font-size:1.25rem; color:{TEXT}; }}
.br-mini .risk {{ font-weight:800; font-size:2rem; line-height:1.1; margin-top:.4rem; }}
.br-reasons {{ margin:.25rem 0 .2rem 1.1rem; padding:0; color:{TEXT}; }}
.br-reasons li {{ margin:.1rem 0; }}

.br-qnote {{ margin:0 0 0 3.4rem; }}
/* Key findings layout: one consistent 18 px gap between blocks (answer, note, KPI row, toggle, charts, cards),
   no negative margins: st.markdown's own -1rem bottom margin is cancelled so HTML blocks never run under the next one */
.st-key-kf_page [data-testid="stVerticalBlock"]:not([class*="st-key-kf_btns"]) {{ gap:18px !important; }}
.st-key-kf_page [data-testid="stMarkdownContainer"] {{ margin-bottom:0 !important; }}
.st-key-kf_page .br-q {{ margin:0; }}
.br-kpirow {{ display:grid; grid-template-columns:repeat(var(--n), minmax(0, 1fr)); gap:16px; align-items:stretch; }}
.br-kpirow .br-kpi {{ height:auto; }}
.br-kpistack {{ display:flex; flex-direction:column; gap:16px; }}
/* equal-height Q3 cards with the buttons aligned at the bottom */
.st-key-kf_cards [data-testid="stHorizontalBlock"] {{ align-items:stretch !important; }}
.st-key-kf_cards [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{ height:100%; }}
[class*="st-key-kf_card_"] {{ height:100%; }}
[class*="st-key-kf_card_"] > div:last-child {{ margin-top:auto; }}

/* Positions to revisit (replay) */
.br-rv {{ line-height:1.25; padding:.05rem 0; }}
.br-rv .top {{ color:{TEXT}; font-weight:700; font-size:.86rem; }}
.br-rv .why {{ color:{MUTED}; font-size:.8rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.st-key-rv_panel {{ gap:.3rem !important; }}
.st-key-rv_panel [data-testid="stVerticalBlock"] {{ gap:.3rem !important; }}
.st-key-rv_panel .stButton > button {{ min-height:2.1rem; padding-top:.1rem; padding-bottom:.1rem; }}

/* revisit rows: fixed-width move button, reason flexible, Lichess link only as wide as its text */
.st-key-rv_panel [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) {{ flex:0 0 5.6rem !important; width:5.6rem !important; min-width:5.6rem !important; }}
.st-key-rv_panel [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{ flex:1 1 0 !important; width:auto !important; min-width:0 !important; }}
.st-key-rv_panel [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {{ flex:0 0 auto !important; width:auto !important; min-width:0 !important; }}

/* What-if sentence (simulator) */
.br-whatif {{ background:{PANEL}; border-left:4px solid {GREEN}; border-radius:10px; padding:.6rem .9rem; color:{TEXT};
             font-size:1.02rem; margin:.2rem 0 .6rem 0; }}

/* Slider accent */
[data-testid="stSlider"] [role="slider"] {{ box-shadow: 0 0 0 4px rgba(129,182,76,.25); }}
</style>
"""

LOGO_SVG = f"""<svg class="logo" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect width="40" height="40" rx="10" fill="{GREEN}"/>
  <circle cx="20" cy="22" r="11" fill="none" stroke="#FFFFFF" stroke-opacity=".45" stroke-width="2"/>
  <circle cx="20" cy="22" r="6" fill="none" stroke="#FFFFFF" stroke-opacity=".7" stroke-width="2"/>
  <path d="M20 22 L29 12" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round"/>
  <circle cx="29" cy="12" r="3.4" fill="{DANGER}" stroke="#FFFFFF" stroke-width="1.5"/>
  <circle cx="20" cy="22" r="2.2" fill="#FFFFFF"/>
</svg>"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


ASSETS = __import__("pathlib").Path(__file__).resolve().parents[1] / "assets"


def brand_sidebar():
    st.logo(str(ASSETS / "logo_wordmark.svg"), size="large", icon_image=str(ASSETS / "logo_icon.svg"))


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="br-hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def page_title(title: str, info: str):
    st.markdown(f'<div class="br-title"><h2>{title}</h2><span class="br-info">i<span class="br-tip">{info}</span></span></div>',
                unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    return f'<div class="br-kpi"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'


def pill(text: str, kind: str = "") -> str:
    return f'<span class="br-pill {kind}">{text}</span>'
