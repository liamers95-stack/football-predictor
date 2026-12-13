"""
ui/dashboard.py
===============

Dark analytical dashboard (Streamlit + Plotly) for the prediction API.

Run (from the project root, with the API running):
    streamlit run ui/dashboard.py
or start both together with:
    python run.py

Chart colours follow a validated colour-vision-safe dark palette: blue / orange /
aqua for series, one blue ramp for the scoreline heatmap, green/red status colours
only for value / no value (always with a text label too).
"""
from __future__ import annotations

import json
import os
from datetime import date
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

# Palette (dark mode): surfaces, inks, series slots, sequential ramp, status.
SURFACE, PAGE, INK, INK2, GRID, AXIS = "#191919", "#0b0b0b", "#efefef", "#9c9c9c", "#303030", "#474747"
S1, S2, S3 = "#338ced", "#e76624", "#00a888"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
SEQ = ["#1757ac", "#2370cd", "#338ced", "#519ced", "#84b9f3", "#b6d5f8", "#cce3fd"]   # low -> high
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}
LABELS6 = ["0", "1", "2", "3", "4", "5+"]

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(f"""
<style>
  .block-container {{padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px;}}
  .tile {{background:{SURFACE}; border:1px solid rgba(255,255,255,0.10); border-radius:10px;
          padding:12px 14px; height:100%;}}
  .tile .label {{color:{INK2}; font-size:0.78rem; letter-spacing:0.01em;}}
  .tile .value {{color:{INK}; font-size:1.55rem; font-weight:600; line-height:1.25; margin-top:2px;}}
  .tile .sub {{color:{INK2}; font-size:0.78rem; margin-top:2px;}}
  .chip {{display:inline-block; padding:2px 9px; border-radius:999px; font-size:0.75rem;
          border:1px solid rgba(255,255,255,0.14); color:{INK}; margin-right:6px;}}
  .chip.sample {{border-color:#fbb315;}}
  .muted {{color:{INK2}; font-size:0.85rem;}}
  h1, h2, h3 {{letter-spacing:-0.01em;}}
</style>""", unsafe_allow_html=True)


# ======================================================================================
# API access
# ======================================================================================

def _request(method: str, path: str, **kw) -> Tuple[Optional[dict], Optional[str]]:
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=120, **kw)
    except requests.ConnectionError:
        return None, "unreachable"
    if r.status_code >= 400:
        try:
            return None, str(r.json().get("detail", r.text))
        except ValueError:
            return None, r.text
    return r.json(), None


@st.cache_data(ttl=60, show_spinner=False)
def get_json(path: str, params_json: str = "{}") -> Tuple[Optional[dict], Optional[str]]:
    return _request("GET", path, params=json.loads(params_json))


@st.cache_data(ttl=60, show_spinner=False)
def post_json(path: str, payload_json: str) -> Tuple[Optional[dict], Optional[str]]:
    return _request("POST", path, json=json.loads(payload_json))


def api_get(path: str, **params):
    return get_json(path, json.dumps(params, sort_keys=True))


def api_post(path: str, payload: dict):
    return post_json(path, json.dumps(payload, sort_keys=True, default=str))


def require(data, err, what: str):
    if err == "unreachable":
        st.error(f"Can't reach the API at {API_URL}. Start it with `python -m uvicorn api.app:app --port 8000` "
                 f"(or launch everything with `python run.py`).")
        st.stop()
    if err:
        st.error(f"{what}: {err}")
        st.stop()
    return data


# ======================================================================================
# Presentation helpers
# ======================================================================================

def show_chart(fig: go.Figure) -> None:
    try:
        st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
    except Exception:                                   # older Streamlit
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)


def show_table(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def style(fig: go.Figure, height: int = 340, legend: bool = False) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        font=dict(family=FONT, color=INK, size=13), margin=dict(l=56, r=20, t=36 if legend else 16, b=48),
        showlegend=legend, legend=dict(orientation="h", x=0, y=1.12, font=dict(color=INK2), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#262626", bordercolor=GRID, font=dict(color=INK, family=FONT)),
    )
    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=INK2),
                title_font=dict(color=INK2, size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def tile(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(f'<div class="tile"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def pct(p: Optional[float], digits: int = 1) -> str:
    return "–" if p is None else f"{100 * p:.{digits}f}%"


def odds_str(o: Optional[float]) -> str:
    return "–" if o is None or not np.isfinite(o) else f"{o:.2f}"


def heatmap(matrix: List[List[float]], home: str, away: str) -> go.Figure:
    z = np.array(matrix) * 100.0
    zmax = max(float(z.max()), 1e-9)
    idx = list(range(6))
    scale = [[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)]
    fig = go.Figure(go.Heatmap(
        z=z, x=idx, y=idx, colorscale=scale, zmin=0, zmax=zmax, showscale=False, xgap=2, ygap=2,
        customdata=np.array([[[LABELS6[i], LABELS6[j]] for j in idx] for i in idx]),
        hovertemplate=f"{home} %{{customdata[0]}} : %{{customdata[1]}} {away}<br>%{{z:.2f}}%<extra></extra>"))
    for i in idx:
        for j in idx:
            ink = "#0b0b0b" if z[i, j] / zmax > 0.55 else "#ffffff"      # label inside a fill: by luminance
            fig.add_annotation(x=j, y=i, text=f"{z[i, j]:.1f}", showarrow=False,
                               font=dict(color=ink, size=13, family=FONT))
    style(fig, height=440)
    fig.update_xaxes(side="top", title_text=f"{away} goals", showgrid=False, zeroline=False,
                     tickmode="array", tickvals=idx, ticktext=LABELS6, range=[-0.5, 5.5])
    fig.update_yaxes(title_text=f"{home} goals", showgrid=False, zeroline=False, tickmode="array",
                     tickvals=idx, ticktext=LABELS6, range=[5.5, -0.5], scaleanchor="x", scaleratio=1)
    fig.update_layout(margin=dict(l=70, r=10, t=64, b=10))
    return fig


def break_gaps(df: pd.DataFrame, date_col: str = "date", days: int = 45) -> pd.DataFrame:
    """Insert empty rows at long breaks (summer) so lines don't bridge them."""
    df = df.sort_values(date_col).reset_index(drop=True)
    gaps = df[date_col].diff().dt.days > days
    if not gaps.any():
        return df
    blanks = df.loc[gaps, [date_col]].copy()
    blanks[date_col] = blanks[date_col] - pd.Timedelta(days=1)
    return pd.concat([df, blanks], ignore_index=True).sort_values(date_col).reset_index(drop=True)


# ======================================================================================
# Sidebar: league, match, staking, data
# ======================================================================================

health, err = api_get("/health")
require(health, err, "API")
leagues, err = api_get("/leagues")
leagues = require(leagues, err, "Leagues")
by_key = {lg["key"]: lg for lg in leagues}

st.sidebar.markdown("## ⚽ Football Predictor")
league_key = st.sidebar.selectbox("League", list(by_key), format_func=lambda k: by_key[k]["name"])
L = by_key[league_key]
mode_chip = '<span class="chip sample">SAMPLE DATA</span>' if L["data_mode"] == "sample" else '<span class="chip">LIVE DATA</span>'
st.sidebar.markdown(
    f'{mode_chip}<span class="chip">{L["n_matches"]:,} matches</span><br>'
    f'<span class="muted">Last result {L["last_result"]} · xG model: {L["xg_model"] or "none (goals + Elo)"} · '
    f'stacker {"on" if L["stacker_active"] else "off"}</span>', unsafe_allow_html=True)

fx_data, err = api_get(f"/leagues/{league_key}/fixtures", days=45)
fixtures = pd.DataFrame(require(fx_data, err, "Fixtures")["fixtures"])
teams_data, err = api_get(f"/leagues/{league_key}/teams")
team_names = require(teams_data, err, "Teams")["teams"]

st.sidebar.markdown("### Match")
options = []
if len(fixtures):
    for _, r in fixtures.iterrows():
        d = pd.Timestamp(r["date"])
        options.append(f"{d:%a %d %b} · {r['home_team']} v {r['away_team']}")
CUSTOM = "Custom matchup…"
choice = st.sidebar.selectbox("Fixture", options + [CUSTOM], index=0)
fixture_row: Optional[pd.Series] = None
if choice == CUSTOM:
    home = st.sidebar.selectbox("Home", team_names, index=0)
    away = st.sidebar.selectbox("Away", team_names, index=min(1, len(team_names) - 1))
    neutral = st.sidebar.checkbox("Neutral venue", value=False)
    match_date = st.sidebar.date_input("Date", value=date.today())
else:
    fixture_row = fixtures.iloc[options.index(choice)]
    home, away = fixture_row["home_team"], fixture_row["away_team"]
    neutral = bool(fixture_row.get("neutral", False))
    match_date = pd.Timestamp(fixture_row["date"]).date()

st.sidebar.markdown("### Staking")
bankroll = st.sidebar.number_input("Bankroll", min_value=1.0, value=100.0, step=10.0)
kelly = st.sidebar.slider("Kelly fraction", 0.05, 1.0, 0.25, 0.05, help="0.25 = quarter Kelly. Full Kelly over-bets when probabilities are estimates.")
cap = st.sidebar.slider("Max stake per bet (% bankroll)", 1, 10, 5)
min_edge = st.sidebar.slider("Minimum edge to flag (EV %)", 0.0, 10.0, 2.0, 0.5)
margin = st.sidebar.selectbox("Margin removal", ["shin", "power", "proportional"])
commission = st.sidebar.slider("Exchange commission %", 0.0, 10.0, 0.0, 0.5, help="Use for Betfair / Smarkets style prices")
stake_settings = {"bankroll": bankroll, "kelly_multiplier": kelly, "max_stake_fraction": cap / 100.0,
                  "min_edge": min_edge / 100.0, "margin_method": margin, "commission": commission / 100.0}

st.sidebar.markdown("### Data")
c1, c2 = st.sidebar.columns(2)
if c1.button("Update data", help="Fetch fresh results, xG and fixtures (respects rate limits)"):
    res, e = _request("POST", "/admin/update")
    st.sidebar.info("Update started: this can take a few minutes on the first run." if res else f"Not started: {e}")
if c2.button("Reload"):
    _request("POST", "/admin/reload")
    st.cache_data.clear()
    st.rerun()
job, _ = _request("GET", "/admin/status")
if job and job.get("running"):
    st.sidebar.caption(f"Update running since {job.get('started')} … press Reload when it finishes.")
elif job and job.get("finished"):
    st.sidebar.caption(f"Last update finished {job.get('finished')}" + (" with errors" if job.get("error") else ""))


# ======================================================================================
# Prediction (shared by tabs)
# ======================================================================================

if home == away:
    st.warning("Pick two different teams.")
    st.stop()

base_payload = {"league": league_key, "home_team": home, "away_team": away, "neutral": neutral,
                "match_date": str(match_date), **stake_settings}
pred, err = api_post("/predict", base_payload)
pred = require(pred, err, "Prediction")
P, FO = pred["probabilities"], pred["fair_odds"]

title = f"{home} v {away}"
st.markdown(f"## {title}")
sub = f"{by_key[league_key]['name']} · {pd.Timestamp(match_date):%A %d %B %Y}" + (" · neutral venue" if neutral else "")
st.markdown(f'<span class="muted">{sub}</span>', unsafe_allow_html=True)
for note in pred["notes"]:
    st.caption(f"⚠️ {note}")

tab_pred, tab_value, tab_form, tab_ratings, tab_health = st.tabs(
    ["Prediction", "Value finder (+EV)", "Team form", "Ratings", "Model health"])


# ---------------------------------------------------------------- Prediction tab
with tab_pred:
    eg, xg = pred["expected_goals"], pred["projected_xg"]
    cols = st.columns(5)
    tile(cols[0], "Expected goals", f"{eg['home']:.2f} : {eg['away']:.2f}",
         "final scoring rates" + (" (stacked)" if pred["stacker_used"] else ""))
    tile(cols[1], "Projected xG", f"{xg['home']:.2f} : {xg['away']:.2f}" if xg["home"] is not None else "–",
         "xG model incl. penalties" if xg["home"] is not None else "no xG for this league")
    tile(cols[2], f"{home} win", pct(P["home"]), f"fair odds {odds_str(FO['home'])}")
    tile(cols[3], "Draw", pct(P["draw"]), f"fair odds {odds_str(FO['draw'])}")
    tile(cols[4], f"{away} win", pct(P["away"]), f"fair odds {odds_str(FO['away'])}")
    st.write("")

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### Scoreline probabilities (%)")
        show_chart(heatmap(pred["scoreline_matrix"]["probabilities"], home, away))
        with st.expander("Table view"):
            grid = pd.DataFrame(np.array(pred["scoreline_matrix"]["probabilities"]) * 100, index=[f"{home} {l}" for l in LABELS6],
                                columns=[f"{away} {l}" for l in LABELS6]).round(2)
            show_table(grid.reset_index().rename(columns={"index": "home goals"}))
    with right:
        st.markdown("#### Markets")
        rows = [("Over 2.5", "over_2.5"), ("Under 2.5", "under_2.5"), ("BTTS yes", "btts_yes"), ("BTTS no", "btts_no"),
                ("Over 1.5", "over_1.5"), ("Over 3.5", "over_3.5"), ("Home or draw (1X)", "1X"), ("Away or draw (X2)", "X2"),
                (f"Draw no bet: {home}", "dnb_home"), (f"Draw no bet: {away}", "dnb_away"),
                (f"{home} clean sheet", "home_clean_sheet"), (f"{away} clean sheet", "away_clean_sheet")]
        mk = pd.DataFrame([{"Market": n, "Probability": P[k] * 100, "Fair odds": FO[k]} for n, k in rows])
        show_table(mk, column_config={
            "Probability": st.column_config.ProgressColumn("Probability", format="%.1f%%", min_value=0, max_value=100),
            "Fair odds": st.column_config.NumberColumn("Fair odds", format="%.2f")})

        top = pd.DataFrame(pred["top_scorelines"][:8])
        top["pct"] = top["probability"] * 100
        fig = go.Figure(go.Bar(x=top["pct"], y=top["score"], orientation="h", marker=dict(color=S1, cornerradius=4),
                               width=0.55, text=[f"{v:.1f}%" for v in top["pct"]], textposition="outside",
                               textfont=dict(color=INK), cliponaxis=False,
                               hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_xaxes(title_text="Probability (%)", range=[0, top["pct"].max() * 1.25])
        st.markdown("#### Most likely scores")
        show_chart(style(fig, height=300))

    with st.expander("How this prediction was built"):
        c = pred["components"]
        comp = pd.DataFrame([
            {"Component": "Dixon-Coles goals model", f"{home}": c.get("lam_goals_model"), f"{away}": c.get("mu_goals_model")},
            {"Component": "xG model (+ penalty xG)", f"{home}": c.get("lam_xg_model"), f"{away}": c.get("mu_xg_model")},
            {"Component": "Blend", f"{home}": c.get("lam_blend"), f"{away}": c.get("mu_blend")},
            {"Component": "Stacker (if active)", f"{home}": c.get("lam_stacker"), f"{away}": c.get("mu_stacker")},
        ])
        show_table(comp.round(3))
        st.markdown(f"Elo: **{home} {c['elo_home']:.0f}** v **{away} {c['elo_away']:.0f}** "
                    f"(edge {c['elo_diff']:+.0f} incl. home advantage → expected score {c['elo_exp_home']:.2f}). "
                    f"Low-score correction ρ = {pred['rho']:+.3f}.")


# ---------------------------------------------------------------- Value tab
with tab_value:
    st.markdown("Enter bookmaker **decimal odds** for any markets you're looking at (leave 0 to skip). "
                "The model compares its probabilities with the prices and sizes stakes with fractional Kelly.")

    def prefill(key: str) -> float:
        if fixture_row is not None and key in fixture_row and pd.notna(fixture_row[key]):
            return float(fixture_row[key])
        return 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**Match result**")
        o_home = st.number_input(f"{home}", min_value=0.0, value=prefill("odds_home"), step=0.05, format="%.2f", key="o_h")
        o_draw = st.number_input("Draw", min_value=0.0, value=prefill("odds_draw"), step=0.05, format="%.2f", key="o_d")
        o_away = st.number_input(f"{away}", min_value=0.0, value=prefill("odds_away"), step=0.05, format="%.2f", key="o_a")
    with c2:
        st.markdown("**Goals 2.5**")
        o_over = st.number_input("Over 2.5", min_value=0.0, value=prefill("odds_over25"), step=0.05, format="%.2f", key="o_o")
        o_under = st.number_input("Under 2.5", min_value=0.0, value=prefill("odds_under25"), step=0.05, format="%.2f", key="o_u")
    with c3:
        st.markdown("**Both teams to score**")
        o_by = st.number_input("BTTS yes", min_value=0.0, value=0.0, step=0.05, format="%.2f", key="o_by")
        o_bn = st.number_input("BTTS no", min_value=0.0, value=0.0, step=0.05, format="%.2f", key="o_bn")
    with c4:
        st.markdown("**Draw no bet**")
        o_dh = st.number_input(f"DNB {home}", min_value=0.0, value=0.0, step=0.05, format="%.2f", key="o_dh")
        o_da = st.number_input(f"DNB {away}", min_value=0.0, value=0.0, step=0.05, format="%.2f", key="o_da")

    st.markdown("**Bet builder / correct score**  ·  legs are priced together from the joint score grid")
    legs_all = (["home", "draw", "away", "btts_yes", "btts_no", "home_clean_sheet", "away_clean_sheet"]
                + [f"{s}_{l}" for l in ("0.5", "1.5", "2.5", "3.5", "4.5") for s in ("over", "under")]
                + [f"{t}_{s}_{l}" for t in ("home", "away") for s in ("over", "under") for l in ("0.5", "1.5", "2.5")]
                + [f"cs_{i}-{j}" for i in range(5) for j in range(5)])
    b1, b2 = st.columns([3, 1])
    combo_legs = b1.multiselect("Legs", legs_all, default=[], placeholder="e.g. home + btts_yes")
    combo_odds = b2.number_input("Combo odds", min_value=0.0, value=0.0, step=0.1, format="%.2f")

    book = {k: v for k, v in {"home": o_home, "draw": o_draw, "away": o_away, "over_2.5": o_over, "under_2.5": o_under,
                              "btts_yes": o_by, "btts_no": o_bn, "dnb_home": o_dh, "dnb_away": o_da}.items() if v > 1.0}
    if combo_legs and combo_odds > 1.0:
        book[" & ".join(combo_legs)] = combo_odds
    if combo_legs:
        jp, e = api_post("/predict", {**base_payload, "book_odds": {" & ".join(combo_legs): 100.0}})
        if jp and jp["value_bets"]:
            p_combo = jp["value_bets"][0]["model_prob"]
            st.caption(f"Model probability for {' & '.join(combo_legs)}: {pct(p_combo, 2)} · fair odds {1 / max(p_combo, 1e-9):.2f}")

    if not book:
        st.info("Add at least one price above to check for value.")
    else:
        res, err = api_post("/predict", {**base_payload, "book_odds": book})
        res = require(res, err, "Value check")
        vb = pd.DataFrame(res["value_bets"])
        n_val = int(vb["is_value"].sum())
        total = float(vb.loc[vb["is_value"], "stake"].sum())
        cols = st.columns(3)
        tile(cols[0], "Selections with value", f"{n_val} of {len(vb)}", f"edge above {min_edge:.1f}%")
        tile(cols[1], "Suggested total stake", f"{total:,.2f}", f"{kelly:.2f} Kelly, cap {cap}% per bet")
        best = vb.iloc[0]
        tile(cols[2], "Best edge", f"{100 * best['edge']:+.1f}%", f"{best['selection']} at {best['book_odds']:.2f}")
        st.write("")
        table = pd.DataFrame({
            "Verdict": np.where(vb["is_value"], "✓ Value", "✗ No value"), "Selection": vb["selection"],
            "Model %": vb["model_prob"] * 100, "Fair odds": vb["fair_odds"], "Book odds": vb["book_odds"],
            "Bookmaker % (no margin)": vb["market_prob"] * 100, "EV per unit": vb["edge"],
            "Full Kelly %": vb["kelly_full"] * 100, "Stake": vb["stake"]})
        show_table(table, column_config={
            "Model %": st.column_config.NumberColumn(format="%.1f"), "Fair odds": st.column_config.NumberColumn(format="%.2f"),
            "Book odds": st.column_config.NumberColumn(format="%.2f"),
            "Bookmaker % (no margin)": st.column_config.NumberColumn(format="%.1f"),
            "EV per unit": st.column_config.NumberColumn(format="%+.3f"), "Full Kelly %": st.column_config.NumberColumn(format="%.1f"),
            "Stake": st.column_config.NumberColumn(format="%.2f")})

        priced = vb.dropna(subset=["market_prob"])
        if len(priced):
            fig = go.Figure()
            fig.add_trace(go.Bar(y=priced["selection"], x=priced["model_prob"] * 100, name="Model", orientation="h",
                                 marker=dict(color=S1, cornerradius=4), width=0.35, offsetgroup="m",
                                 hovertemplate="%{y}: model %{x:.1f}%<extra></extra>"))
            fig.add_trace(go.Bar(y=priced["selection"], x=priced["market_prob"] * 100, name="Bookmaker (margin removed)",
                                 orientation="h", marker=dict(color=S2, cornerradius=4), width=0.35, offsetgroup="b",
                                 hovertemplate="%{y}: bookmaker %{x:.1f}%<extra></extra>"))
            fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(title_text="Probability (%)")
            st.markdown("#### Model v bookmaker")
            show_chart(style(fig, height=110 + 48 * len(priced), legend=True))

    with st.expander("How value and stakes are calculated"):
        st.markdown(
            "- **EV per unit** = p × (odds − 1) − (1 − p − p_push). Positive means the price is bigger than the fair odds 1/p.\n"
            "- **Kelly** stake f* = (b·p − q) / (b·(p + q)) with b = net odds, q = P(lose); draw-no-bet refunds are handled.\n"
            "- **Fractional Kelly** (default ¼) and a per-bet cap protect against model error: "
            "probabilities are estimates, and full Kelly on a noisy edge over-bets.\n"
            "- **Bookmaker %** strips the margin from complete markets (Shin by default). "
            "Large gaps to the model usually mean missing information (injuries, rotation), not free money.\n"
            "- The real test of an edge is **closing-line value**: see Model health.")


# ---------------------------------------------------------------- Form tab
with tab_form:
    c1, c2 = st.columns([2, 1])
    default_idx = team_names.index(home) if home in team_names else 0
    team = c1.selectbox("Team", team_names, index=default_idx, key="form_team")
    window = c2.select_slider("Rolling window (matches)", options=[3, 5, 8, 10], value=5)
    form, err = api_get(f"/leagues/{league_key}/form/{team}", window=window, last=60)
    if err:
        st.info(err)
    else:
        fm = pd.DataFrame(form["matches"])
        fm["date"] = pd.to_datetime(fm["date"])
        for c in ("gf", "ga", "xgf", "xga", "roll_gf", "roll_ga", "roll_xgf", "roll_xga", "elo"):
            if c in fm.columns:
                fm[c] = pd.to_numeric(fm[c], errors="coerce")      # JSON nulls -> NaN
        fg = break_gaps(fm)
        use_xg = form["has_xg"]
        f_col, a_col = ("roll_xgf", "roll_xga") if use_xg else ("roll_gf", "roll_ga")
        label = "xG" if use_xg else "goals"
        fig = go.Figure()
        for col, name, color in ((f_col, f"{label} for", S1), (a_col, f"{label} against", S2)):
            fig.add_trace(go.Scatter(x=fg["date"], y=fg[col], name=name, mode="lines",
                                     line=dict(color=color, width=2), connectgaps=False,
                                     customdata=np.stack([fg["opp"].astype(object).where(fg["opp"].notna(), ""),
                                                          fg["venue"].astype(object).where(fg["venue"].notna(), ""),
                                                          fg["gf"].fillna(-1), fg["ga"].fillna(-1)], axis=1),
                                     hovertemplate=(f"%{{x|%d %b %Y}} v %{{customdata[0]}} (%{{customdata[1]}})<br>"
                                                    f"score %{{customdata[2]}}-%{{customdata[3]}}<br>{name} "
                                                    f"({window}-match avg) %{{y:.2f}}<extra></extra>")))
            end = fm.dropna(subset=[col]).iloc[-1:]
            fig.add_trace(go.Scatter(x=end["date"], y=end[col], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(size=9, color=color, line=dict(color=SURFACE, width=2))))
        fig.update_yaxes(title_text=f"{label} per match ({window}-match rolling)", rangemode="tozero")
        st.markdown(f"#### {team}: rolling {label} for and against")
        if not use_xg:
            st.caption("No xG source for this league, so this shows goals.")
        show_chart(style(fig, height=340, legend=True))

        if "elo" in fm.columns and fm["elo"].notna().any():
            fig2 = go.Figure(go.Scatter(x=fg["date"], y=fg["elo"], mode="lines", line=dict(color=S1, width=2),
                                        connectgaps=False, hovertemplate="%{x|%d %b %Y}: %{y:.0f}<extra></extra>"))
            fig2.update_yaxes(title_text="Elo rating (pre-match)")
            st.markdown(f"#### Elo rating · now {form['elo_now']:.0f}")
            show_chart(style(fig2, height=260))

        st.markdown("#### Recent matches")
        last = fm.sort_values("date", ascending=False).head(12)
        show_table(pd.DataFrame({
            "Date": last["date"].dt.strftime("%d %b %Y"), "Opponent": last["opp"], "Venue": last["venue"],
            "Competition": last["competition"], "Score": last["gf"].astype(int).astype(str) + "-" + last["ga"].astype(int).astype(str),
            "Result": last["result"], "xG": last["xgf"].round(2), "xGA": last["xga"].round(2)}))


# ---------------------------------------------------------------- Ratings tab
with tab_ratings:
    rt, err = api_get(f"/leagues/{league_key}/ratings")
    rt = pd.DataFrame(require(rt, err, "Ratings")["ratings"])
    st.markdown("#### Attack v defence")
    st.caption("Right = scores more than league average. Up = concedes less. Top five by net rating are labelled.")
    top5 = set(rt.nsmallest(5, "rank")["team"])
    fig = go.Figure(go.Scatter(
        x=rt["attack"], y=rt["defence"], mode="markers+text",
        text=[t if t in top5 else "" for t in rt["team"]], textposition="top center", textfont=dict(color=INK, size=12),
        marker=dict(size=11, color=S1, line=dict(color=SURFACE, width=2)),
        customdata=np.stack([rt["team"], rt["elo"].fillna(0)], axis=1),
        hovertemplate="%{customdata[0]}<br>attack %{x:+.2f} · defence %{y:+.2f}<br>Elo %{customdata[1]:.0f}<extra></extra>"))
    for axis in ("x", "y"):
        getattr(fig, f"add_{'v' if axis == 'x' else 'h'}line")(0, line=dict(color=INK2, width=1.5, dash="dash"))
    fig.update_xaxes(title_text="Attack (log scoring rate v average)")
    fig.update_yaxes(title_text="Defence (higher = concedes less)")
    show_chart(style(fig, height=460))
    view = rt[["rank", "team", "attack", "defence", "net", "elo", "attack_mult", "concede_mult"]].copy()
    view.columns = ["#", "Team", "Attack", "Defence", "Net", "Elo", "Goals × avg", "Conceded × avg"]
    show_table(view.round(3), column_config={"Elo": st.column_config.NumberColumn(format="%.0f")})


# ---------------------------------------------------------------- Model health tab
with tab_health:
    bt, err = api_get(f"/leagues/{league_key}/backtest")
    if err:
        st.info(err)
    else:
        m = bt["metrics"]
        st.markdown(f"Walk-forward test on **{m['n']} matches** from {m['from']} to {m['to']} "
                    f"({bt['data_mode']} data). Every prediction used only data available before the match. "
                    "Lower is better for all three scores.")
        rows = [("Model", m["model"]["1x2"])]
        if "market" in m:
            rows += [("Model (matches with odds)", m["market"]["model_same_matches"]),
                     ("Bookmaker closing line, margin removed", m["market"]["1x2"])]
        if "naive" in m:
            rows.append(("Naive base rates", m["naive"]["1x2"]))
        show_table(pd.DataFrame([{"Forecast": n, "Log-loss": s["log_loss"], "Brier": s["brier"], "RPS": s["rps"],
                                  "Accuracy %": 100 * s["accuracy"]} for n, s in rows]),
                   column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ("Log-loss", "Brier", "RPS")}
                   | {"Accuracy %": st.column_config.NumberColumn(format="%.1f")})
        if "market" in m:
            gap = m["market"]["model_same_matches"]["log_loss"] - m["market"]["1x2"]["log_loss"]
            st.caption(f"Log-loss gap to the bookmaker: {gap:+.4f}. Matching a sharp closing line is hard; "
                       "a small gap with positive closing-line value on selected bets is what to look for.")

        cal = bt["calibration"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                                 line=dict(color=INK2, width=1.5, dash="dash"), hoverinfo="skip"))
        for key, name, color in (("home", "Home win", S1), ("draw", "Draw", S2), ("away", "Away win", S3)):
            c = pd.DataFrame(cal.get(key, []))
            if len(c):
                fig.add_trace(go.Scatter(x=c["predicted"], y=c["observed"], name=name, mode="lines+markers",
                                         line=dict(color=color, width=2), marker=dict(size=8, color=color, line=dict(color=SURFACE, width=2)),
                                         customdata=c["n"], hovertemplate=f"{name}<br>predicted %{{x:.2f}} · observed %{{y:.2f}}<br>n = %{{customdata}}<extra></extra>"))
        fig.update_xaxes(title_text="Predicted probability", range=[0, 1])
        fig.update_yaxes(title_text="Observed frequency", range=[0, 1])
        st.markdown("#### Calibration")
        show_chart(style(fig, height=380, legend=True))

        b = bt.get("betting", {})
        if b.get("n_bets"):
            st.markdown("#### Value-bet simulation (pre-match prices, edge > 3%)")
            cols = st.columns(4)
            tile(cols[0], "Bets", f"{b['n_bets']:,}", f"hit rate {pct(b['hit_rate'])}")
            tile(cols[1], "Flat-stake ROI", f"{100 * b['flat_roi']:+.1f}%", "1 unit per bet")
            tile(cols[2], "Closing-line value", f"{100 * b['avg_clv']:+.2f}%" if b.get("avg_clv") is not None else "–",
                 "average, the best edge signal")
            tile(cols[3], "Quarter-Kelly bankroll", f"× {b['kelly_final_bankroll']:.2f}",
                 f"max drawdown {100 * b['kelly_max_drawdown']:.0f}%")
            st.caption("Past results on these prices don't guarantee future returns. Treat a positive ROI without positive "
                       "closing-line value as likely luck.")
        if bt.get("stacker"):
            s = bt["stacker"]
            st.markdown("#### ML stacker")
            if "error" in s:
                st.caption(f"Not trained: {s['error']}")
            else:
                st.caption(f"Holdout log-loss {s['holdout_logloss_stacker']:.4f} v blend {s['holdout_logloss_blend']:.4f} "
                           f"on {s['holdout_n']} matches: {'adopted' if s['adopted'] else 'not adopted (the blend stays)'}.")
        if bt.get("tuning"):
            with st.expander("Tuning grid (xi × goals weight, log-loss)"):
                tg = pd.DataFrame(bt["tuning"]).pivot(index="xi", columns="goals_weight", values="log_loss")
                show_table(tg.round(4).reset_index())
        with st.expander("Settings in use"):
            st.json(bt["config"])
