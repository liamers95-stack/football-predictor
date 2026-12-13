"""
streamlit_app.py
================

Phone-friendly, single-program version of the dashboard, made for Streamlit
Community Cloud (free hosting). It runs the engine directly, so no separate API
process is needed.

Run locally:   streamlit run streamlit_app.py
On Streamlit Cloud: deploy this repository; the main file is streamlit_app.py.
Optional secret (app Settings > Secrets):   FOOTBALL_DATA_API_KEY = "your-key"
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Pass a key stored in Streamlit secrets to the data pipeline (read from the environment).
try:
    if "FOOTBALL_DATA_API_KEY" in st.secrets:
        os.environ["FOOTBALL_DATA_API_KEY"] = str(st.secrets["FOOTBALL_DATA_API_KEY"])
except Exception:                       # no secrets file locally: fine
    pass

import api.app as core                                    # noqa: E402  (reused as plain functions)
from api.schemas import PredictRequest                     # noqa: E402
from engine.data_pipeline import LEAGUES, HttpClient, Pipeline, default_seasons  # noqa: E402

logging.basicConfig(level=logging.INFO)

SURFACE, INK, INK2, GRID, AXIS = "#191919", "#efefef", "#9c9c9c", "#303030", "#474747"
S1, S2 = "#338ced", "#e76624"
SEQ = ["#1757ac", "#2370cd", "#338ced", "#519ced", "#84b9f3", "#b6d5f8", "#cce3fd"]
LABELS6 = ["0", "1", "2", "3", "4", "5+"]
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
CFG = {"displayModeBar": False}

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown(f"""<style>
  .block-container {{padding-top:3rem; padding-left:0.8rem; padding-right:0.8rem; max-width:720px;}}
  .row {{display:flex; gap:8px; margin:6px 0 10px 0;}}
  .tile {{flex:1; background:{SURFACE}; border:1px solid rgba(255,255,255,0.10); border-radius:10px;
          padding:8px 10px; min-width:0;}}
  .tile .l {{color:{INK2}; font-size:0.72rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}}
  .tile .v {{color:{INK}; font-size:1.25rem; font-weight:600; line-height:1.3;}}
  .tile .s {{color:{INK2}; font-size:0.72rem;}}
  .muted {{color:{INK2}; font-size:0.82rem;}}
</style>""", unsafe_allow_html=True)


# ======================================================================================
# Engine (cached across visits)
# ======================================================================================

@st.cache_resource
def shared() -> dict:
    """State shared by every visitor and every page reload: background downloads and
    the data version (bumped after a download so the models refit)."""
    return {"version": 0, "jobs": {}}


SHARED = shared()


@st.cache_resource(show_spinner="Fitting the models (about 10 seconds)...")
def load_engine(version: int) -> dict:
    core.reload_all()
    return {k: v.data.mode for k, v in core.STATE.items()}


class _JobLog(logging.Handler):
    """Copies pipeline log lines into the running job so the page can show progress."""
    def __init__(self, job: dict):
        super().__init__(level=logging.INFO)
        self.job = job

    def emit(self, record):
        self.job["log"].append(f"{time.strftime('%H:%M:%S')} {record.getMessage()}"[:200])


def _download(league_key: str, job: dict) -> None:
    handler = _JobLog(job)
    lg = logging.getLogger("engine")
    lg.addHandler(handler)
    lg.setLevel(logging.INFO)
    try:
        client = HttpClient(retries=1, timeout=20)
        rep = Pipeline(client, seasons=default_seasons(4)).run([league_key])[league_key]
        job["result"] = {"mode": rep.mode, "warnings": rep.warnings, "sources": rep.sources}
        if rep.mode != "failed":
            SHARED["version"] += 1
    except Exception as exc:
        job["result"] = {"mode": "failed", "warnings": [f"{type(exc).__name__}: {exc}"], "sources": {}}
    finally:
        lg.removeHandler(handler)
        job["running"] = False
        job["finished"] = time.time()


def start_download(league_key: str) -> None:
    job = SHARED["jobs"].get(league_key)
    if job and job["running"]:
        return
    job = {"running": True, "started": time.time(), "log": [], "result": None, "finished": None}
    SHARED["jobs"][league_key] = job
    threading.Thread(target=_download, args=(league_key, job), daemon=True).start()


modes = load_engine(SHARED["version"])


def safe(fn, *args, **kw):
    try:
        return fn(*args, **kw), None
    except core.HTTPException as exc:
        return None, str(exc.detail)


def tiles(items) -> None:
    html = "".join(f'<div class="tile"><div class="l">{l}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
                   for l, v, s in items)
    st.markdown(f'<div class="row">{html}</div>', unsafe_allow_html=True)


def style(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    fig.update_layout(paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height, showlegend=legend,
                      font=dict(family=FONT, color=INK, size=12), margin=dict(l=40, r=10, t=30 if legend else 10, b=30),
                      legend=dict(orientation="h", x=0, y=1.15, font=dict(color=INK2)),
                      hoverlabel=dict(bgcolor="#262626", font=dict(color=INK)))
    for ax in (fig.update_xaxes, fig.update_yaxes):
        ax(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=INK2), title_font=dict(color=INK2))
    return fig


def show(fig: go.Figure) -> None:
    try:
        st.plotly_chart(fig, width="stretch", config=CFG)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, config=CFG)


def table(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def pct(p) -> str:
    return "–" if p is None else f"{100 * p:.0f}%"


# ======================================================================================
# Pick league and match
# ======================================================================================

st.markdown("### ⚽ Football Predictor")
names = {k: LEAGUES[k].name for k in core.STATE}
league = st.selectbox("League", list(names), format_func=names.get)
mode = modes.get(league, "sample")

if mode == "sample":
    st.warning("Showing **sample data** (invented teams). Tap below to load real results and fixtures.")
job = SHARED["jobs"].get(league)
running = bool(job and job["running"])
if st.button(f"⬇️ Get latest data for {names[league]}", use_container_width=True, disabled=running):
    start_download(league)
    st.rerun()
if job:
    if running:
        st.info(f"Downloading in the background ({int(time.time() - job['started'])}s so far). "
                "You can lock your phone; come back and it'll carry on.")
        for line in job["log"][-6:]:
            st.caption(line)
    elif job["result"] and time.time() - job["finished"] < 600:
        res = job["result"]
        if res["mode"] == "failed":
            st.error("Couldn't get data. Details:")
        else:
            st.success(f"Data updated: {res['sources']}")
        for w in res["warnings"][:6]:
            st.caption(f"⚠️ {w}")

fx, _ = safe(core.fixtures, league, days=45)
fixtures = pd.DataFrame(fx["fixtures"]) if fx else pd.DataFrame()
teams = core.team_list(core.get_state(league), "active")

options = [f"{pd.Timestamp(r['date']):%a %d %b} · {r['home_team']} v {r['away_team']}" for _, r in fixtures.iterrows()]
CUSTOM = "Pick any two teams…"
choice = st.selectbox("Match", options + [CUSTOM])
fx_row = None
if choice == CUSTOM:
    c1, c2 = st.columns(2)
    home = c1.selectbox("Home", teams, index=0)
    away = c2.selectbox("Away", teams, index=min(1, len(teams) - 1))
    neutral = st.checkbox("Neutral venue")
    match_date = date.today()
else:
    fx_row = fixtures.iloc[options.index(choice)]
    home, away = fx_row["home_team"], fx_row["away_team"]
    neutral, match_date = bool(fx_row["neutral"]), pd.Timestamp(fx_row["date"]).date()

if home == away:
    st.info("Pick two different teams.")
    st.stop()

req = PredictRequest(league=league, home_team=home, away_team=away, neutral=neutral, match_date=match_date)
pred = core.predict(req)
P, FO, eg, xg = pred["probabilities"], pred["fair_odds"], pred["expected_goals"], pred["projected_xg"]

# ======================================================================================
# Prediction
# ======================================================================================

st.markdown(f"#### {home} v {away}")
st.markdown(f'<span class="muted">{pd.Timestamp(match_date):%a %d %b %Y}'
            f'{" · neutral" if neutral else ""}</span>', unsafe_allow_html=True)
tiles([(f"{home}", pct(P["home"]), f"fair {FO['home']:.2f}"),
       ("Draw", pct(P["draw"]), f"fair {FO['draw']:.2f}"),
       (f"{away}", pct(P["away"]), f"fair {FO['away']:.2f}")])
tiles([("Over 2.5", pct(P["over_2.5"]), f"fair {FO['over_2.5']:.2f}"),
       ("BTTS", pct(P["btts_yes"]), f"fair {FO['btts_yes']:.2f}"),
       ("Exp. goals", f"{eg['home']:.1f}–{eg['away']:.1f}",
        f"xG {xg['home']:.1f}–{xg['away']:.1f}" if xg["home"] is not None else "no xG")])

tab_scores, tab_value, tab_more = st.tabs(["Scores", "Value check", "More"])

with tab_scores:
    z = np.array(pred["scoreline_matrix"]["probabilities"]) * 100
    idx = list(range(6))
    fig = go.Figure(go.Heatmap(z=z, x=idx, y=idx, xgap=2, ygap=2, showscale=False, zmin=0, zmax=z.max(),
                               colorscale=[[i / 6, c] for i, c in enumerate(SEQ)],
                               hovertemplate="%{y}-%{x}: %{z:.1f}%<extra></extra>"))
    for i in idx:
        for j in idx:
            fig.add_annotation(x=j, y=i, text=f"{z[i, j]:.0f}" if z[i, j] >= 0.5 else "", showarrow=False,
                               font=dict(color="#0b0b0b" if z[i, j] / z.max() > 0.55 else "#ffffff", size=12))
    style(fig, 330)
    fig.update_xaxes(side="top", tickvals=idx, ticktext=LABELS6, title_text=f"{away} goals", showgrid=False, range=[-0.5, 5.5])
    fig.update_yaxes(tickvals=idx, ticktext=LABELS6, title_text=f"{home} goals", showgrid=False, range=[5.5, -0.5])
    fig.update_layout(margin=dict(l=40, r=6, t=40, b=6))
    st.caption("Chance of each exact score (%). Tap a square for the exact figure.")
    show(fig)
    top = pd.DataFrame(pred["top_scorelines"][:6])
    table(pd.DataFrame({"Score": top["score"], "Chance": (top["probability"] * 100).round(1).astype(str) + "%",
                        "Fair odds": (1 / top["probability"]).round(2)}))

with tab_value:
    st.caption("Type the bookie's odds (leave 0 to skip). Green = the price is bigger than it should be.")

    def pre(k):
        return float(fx_row[k]) if fx_row is not None and k in fx_row and pd.notna(fx_row[k]) else 0.0

    c1, c2, c3 = st.columns(3)
    o = {"home": c1.number_input(home[:12], 0.0, value=pre("odds_home"), step=0.05, format="%.2f"),
         "draw": c2.number_input("Draw", 0.0, value=pre("odds_draw"), step=0.05, format="%.2f"),
         "away": c3.number_input(away[:12], 0.0, value=pre("odds_away"), step=0.05, format="%.2f")}
    c1, c2, c3 = st.columns(3)
    o["over_2.5"] = c1.number_input("Over 2.5", 0.0, value=pre("odds_over25"), step=0.05, format="%.2f")
    o["under_2.5"] = c2.number_input("Under 2.5", 0.0, value=pre("odds_under25"), step=0.05, format="%.2f")
    o["btts_yes"] = c3.number_input("BTTS yes", 0.0, value=0.0, step=0.05, format="%.2f")
    legs = st.multiselect("Bet builder legs (optional)", ["home", "draw", "away", "btts_yes", "btts_no", "over_1.5",
                          "over_2.5", "under_2.5", "over_3.5", "home_clean_sheet", "away_clean_sheet"])
    if legs:
        o[" & ".join(legs)] = st.number_input("Bet builder odds", 0.0, value=0.0, step=0.1, format="%.2f")
    bank = st.number_input("Bankroll (£)", 1.0, value=100.0, step=10.0)
    book = {k: v for k, v in o.items() if v > 1.0}
    if legs and " & ".join(legs) not in book:
        pc = core.predict(PredictRequest(**{**req.model_dump(), "book_odds": {" & ".join(legs): 100.0}}))
        p_combo = pc["value_bets"][0]["model_prob"]
        st.caption(f"Model chance for that bet builder: {100 * p_combo:.1f}% · fair odds {1 / p_combo:.2f}")
    if book:
        res = core.predict(PredictRequest(**{**req.model_dump(), "book_odds": book, "bankroll": bank}))
        nice = {"home": home, "away": away, "draw": "Draw", "over_2.5": "Over 2.5", "under_2.5": "Under 2.5",
                "btts_yes": "BTTS yes"}
        for b in res["value_bets"]:
            b["selection"] = nice.get(b["selection"], b["selection"].replace("_", " "))
            verdict = "✅ Value" if b["is_value"] else "❌ No value"
            stake = f" · stake £{b['stake']:.2f}" if b["is_value"] else ""
            colour = "#0aac23" if b["is_value"] else "#474747"
            st.markdown(f'<div class="tile" style="border-left:4px solid {colour}; margin-bottom:6px;">'
                        f'<div class="v" style="font-size:1rem;">{verdict}: {b["selection"]} @ {b["book_odds"]:.2f}</div>'
                        f'<div class="s">model {100 * b["model_prob"]:.1f}% · fair {b["fair_odds"]:.2f} · '
                        f'edge {100 * b["edge"]:+.1f}%{stake}</div></div>', unsafe_allow_html=True)
        st.caption("Stakes are quarter Kelly, capped at 5% of bankroll. These are estimates, not certainties.")

with tab_more:
    team = st.selectbox("Team form", [home, away])
    form, err = safe(core.form, league, team, window=5, last=30)
    if form:
        fm = pd.DataFrame(form["matches"])
        fm["date"] = pd.to_datetime(fm["date"])
        for c in ("roll_xgf", "roll_xga", "roll_gf", "roll_ga", "gf", "ga"):
            fm[c] = pd.to_numeric(fm[c], errors="coerce")
        f_col, a_col, lab = ("roll_xgf", "roll_xga", "xG") if form["has_xg"] else ("roll_gf", "roll_ga", "goals")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fm["date"], y=fm[f_col], name=f"{lab} for", line=dict(color=S1, width=2)))
        fig.add_trace(go.Scatter(x=fm["date"], y=fm[a_col], name=f"{lab} against", line=dict(color=S2, width=2)))
        fig.update_yaxes(title_text=f"{lab} per game (last 5)", rangemode="tozero")
        show(style(fig, 260, legend=True))
        last = fm.sort_values("date", ascending=False).head(6)
        table(pd.DataFrame({"Date": last["date"].dt.strftime("%d %b"), "v": last["opp"], "": last["venue"],
                            "Score": last["gf"].astype(int).astype(str) + "-" + last["ga"].astype(int).astype(str)}))
    bt, err = safe(core.backtest, league)
    if bt:
        m = bt["metrics"]["model"]["1x2"]
        line = f"Tested on {bt['metrics']['n']} past matches: log-loss {m['log_loss']:.3f}"
        if "market" in bt["metrics"]:
            line += f" (bookmakers {bt['metrics']['market']['1x2']['log_loss']:.3f}, lower is better)"
        st.caption(line)


if running:
    time.sleep(4)
    st.rerun()
