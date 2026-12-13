"""
api/app.py
==========

FastAPI backend for the prediction engine.

Run from the project root:
    python -m uvicorn api.app:app --port 8000          (docs at http://127.0.0.1:8000/docs)

On start-up every league is loaded (live data from data/processed if the pipeline has
run, otherwise the bundled sample) and fitted. Tuned settings and an adopted stacker
from backtest.py are picked up automatically.

Endpoints
    GET  /health
    GET  /leagues                              status of every league
    GET  /leagues/{league}/teams               team list (?scope=active|all|ucl)
    GET  /leagues/{league}/fixtures            upcoming fixtures with headline probabilities
    GET  /leagues/{league}/ratings             attack / defence / Elo table
    GET  /leagues/{league}/form/{team}         per-match form series for charts
    GET  /leagues/{league}/backtest            saved walk-forward results
    GET  /markets                              supported selection keys
    POST /predict                              full prediction, optional value bets
    POST /value                                value bets for given probabilities and odds
    POST /admin/reload                         reload data from disk and refit
    POST /admin/update                         run the data pipeline in the background, then reload
    GET  /admin/status                         background job status
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date, datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import LeagueStatus, PredictRequest, PredictResponse, ValueRequest
from engine.backtest import SAVED_DIR, league_config
from engine.data_pipeline import LEAGUES, HttpClient, LeagueData, Pipeline, default_seasons, load_league_data
from engine.features import fixture_features, form_series
from engine.model import (AWAY, COMPETITION, DATE, HOME, NEUTRAL, OU_LINES, MatchPredictor, ModelConfig,
                          find_value_bets, _split_legs)

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@dataclass
class LeagueState:
    key: str
    data: LeagueData
    predictor: MatchPredictor
    config: ModelConfig
    fitted_at: datetime
    fit_seconds: float
    backtest: Optional[dict]


STATE: Dict[str, LeagueState] = {}
LOCK = threading.RLock()
JOB: Dict[str, object] = {"running": False, "started": None, "finished": None, "leagues": None,
                          "result": None, "error": None}


# ======================================================================================
# Helpers
# ======================================================================================

def clean(v):
    """JSON-safe conversion (NaN/inf -> None, numpy -> python, timestamps -> ISO)."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return None if pd.isna(v) else v.isoformat()[:10]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def text(s: pd.Series) -> pd.Series:
    """Text column with blanks for missing values, whatever the stored dtype."""
    return s.astype(object).where(s.notna(), "")


def records(df: pd.DataFrame) -> List[dict]:
    return [clean(r) for r in df.to_dict(orient="records")]


def build_state(key: str) -> LeagueState:
    data = load_league_data(key)
    cfg = league_config(key, data_mode=data.mode)
    t0 = time.time()
    predictor = MatchPredictor(cfg).fit(data.matches, initial_elo=data.seeds or None)
    stacker_path = SAVED_DIR / f"{key}_stacker.joblib"
    if stacker_path.exists():
        import joblib
        obj = joblib.load(stacker_path)
        if obj.get("data_mode", data.mode) == data.mode:
            predictor.set_stacker(obj["stacker"], obj["rho"])
    bt_path = SAVED_DIR / f"{key}_backtest.json"
    backtest = json.loads(bt_path.read_text(encoding="utf-8")) if bt_path.exists() else None
    if backtest and backtest.get("data_mode") != data.mode:
        backtest = None                               # results belong to a different dataset
    log.info("%s: %s data, %d matches, fitted in %.2fs", key, data.mode, len(data.matches), time.time() - t0)
    return LeagueState(key, data, predictor, cfg, datetime.now(), time.time() - t0, backtest)


def reload_all() -> Dict[str, str]:
    out = {}
    for key in LEAGUES:
        try:
            st = build_state(key)
            with LOCK:
                STATE[key] = st
            out[key] = st.data.mode
        except Exception as exc:
            log.error("Could not load %s: %s", key, exc)
            out[key] = f"error: {exc}"
    return out


def get_state(league: str) -> LeagueState:
    key = league.upper()
    with LOCK:
        st = STATE.get(key)
    if st is None:
        raise HTTPException(404, f"Unknown or unavailable league {league!r}. Known: {sorted(STATE)}")
    return st


def ucl_teams(st: LeagueState, seasons_back: int = 2) -> List[str]:
    m = st.data.matches
    cont = m[m[COMPETITION] == "continental"]
    if cont.empty:
        return st.predictor.teams()
    recent = cont[cont[DATE] >= cont[DATE].max() - pd.Timedelta(days=365 * seasons_back)]
    teams = set(recent[HOME]) | set(recent[AWAY])
    if len(st.data.fixtures):
        teams |= set(st.data.fixtures[HOME]) | set(st.data.fixtures[AWAY])
    return sorted(teams)


def team_list(st: LeagueState, scope: str) -> List[str]:
    if scope == "all":
        return st.predictor.teams()
    if st.key == "UCL" and scope in ("active", "ucl"):
        return ucl_teams(st)
    teams = st.predictor.teams(active_within_days=240)
    if len(st.data.fixtures):
        teams = sorted(set(teams) | set(st.data.fixtures[HOME]) | set(st.data.fixtures[AWAY]))
    return teams


def stake_kwargs(st: LeagueState, req) -> dict:
    c = st.config
    return {"bankroll": req.bankroll,
            "kelly_multiplier": req.kelly_multiplier if req.kelly_multiplier is not None else c.kelly_multiplier,
            "max_stake_fraction": req.max_stake_fraction if req.max_stake_fraction is not None else c.max_stake_fraction,
            "min_edge": req.min_edge if req.min_edge is not None else c.min_edge,
            "margin_method": req.margin_method or c.margin_method,
            "commission": req.commission if req.commission is not None else c.commission}


# ======================================================================================
# App
# ======================================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    reload_all()
    yield


app = FastAPI(title="Football Score Predictor", version="0.3.0", lifespan=lifespan,
              description="Dixon-Coles + xG + Elo engine: scoreline matrices, markets, fair odds and value bets.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    with LOCK:
        loaded = {k: v.data.mode for k, v in STATE.items()}
    return {"status": "ok", "leagues": loaded, "update_running": bool(JOB["running"])}


@app.get("/leagues", response_model=List[LeagueStatus])
def leagues():
    out = []
    with LOCK:
        states = list(STATE.values())
    for st in states:
        m, meta, p = st.data.matches, st.data.meta, st.predictor
        out.append(LeagueStatus(
            key=st.key, name=LEAGUES[st.key].name, data_mode=st.data.mode, n_matches=len(m),
            n_continental=int((m[COMPETITION] == "continental").sum()),
            first_date=str(m[DATE].min().date()) if len(m) else None,
            last_result=str(m[DATE].max().date()) if len(m) else None,
            xg_coverage=float(meta.get("xg_coverage", 0.0)), xg_model=p.xg_source_,
            n_fixtures=len(st.data.fixtures), n_teams=len(team_list(st, "active")),
            fitted_at=st.fitted_at.isoformat(timespec="seconds"), fit_seconds=round(st.fit_seconds, 2),
            config=clean({"xi": st.config.xi, "goals_weight": st.config.goals_weight, "l2_reg": st.config.l2_reg,
                          "elo_prior": st.config.elo_prior, "rho": p.rho_}),
            stacker_active=p.stacker is not None, backtest_available=st.backtest is not None,
            warnings=list(meta.get("warnings", []))[:10]))
    return out


@app.get("/leagues/{league}/teams")
def teams(league: str, scope: str = Query("active", pattern="^(active|all|ucl)$")):
    return {"league": league.upper(), "teams": team_list(get_state(league), scope)}


@app.get("/leagues/{league}/fixtures")
def fixtures(league: str, days: int = Query(30, ge=1, le=365)):
    st = get_state(league)
    fx = st.data.fixtures.copy()
    if fx.empty:
        return {"league": st.key, "fixtures": []}
    fx[DATE] = pd.to_datetime(fx[DATE])
    if st.data.mode == "live":
        today = pd.Timestamp(date.today())
        fx = fx[(fx[DATE] >= today) & (fx[DATE] <= today + pd.Timedelta(days=days))]
    if fx.empty:
        return {"league": st.key, "fixtures": []}
    p = st.predictor
    frame = fx[[DATE, HOME, AWAY, NEUTRAL]].copy()
    frame[NEUTRAL] = frame[NEUTRAL].fillna(0).astype(int)
    if p.stacker is not None:
        feats = [fixture_features(st.data.matches, h, a, d) for h, a, d in zip(frame[HOME], frame[AWAY], frame[DATE])]
        frame = pd.concat([frame.reset_index(drop=True), pd.DataFrame(feats)], axis=1)
    preds = p.predict_frame(frame.reset_index(drop=True))
    fx = fx.reset_index(drop=True)
    out = pd.DataFrame({
        "date": fx[DATE].dt.strftime("%Y-%m-%d"), "time": text(fx["time"]), "stage": text(fx["stage"]),
        "home_team": fx[HOME], "away_team": fx[AWAY], "neutral": fx[NEUTRAL].fillna(0).astype(bool),
        "exp_goals_home": preds["lam"], "exp_goals_away": preds["mu"],
        "p_home": preds["p_home"], "p_draw": preds["p_draw"], "p_away": preds["p_away"],
        "p_over25": preds["p_over_2.5"], "p_btts": preds["p_btts_yes"], "source": text(fx["source"]),
    })
    for c in ("odds_home", "odds_draw", "odds_away", "odds_over25", "odds_under25"):
        out[c] = pd.to_numeric(fx[c], errors="coerce") if c in fx.columns else np.nan
    ev = np.column_stack([out["p_home"] * out["odds_home"], out["p_draw"] * out["odds_draw"],
                          out["p_away"] * out["odds_away"]]) - 1.0
    out["best_ev_1x2"] = np.nanmax(np.where(np.isfinite(ev), ev, np.nan), axis=1) if np.isfinite(ev).any() else np.nan
    return {"league": st.key, "fixtures": records(out)}


@app.get("/leagues/{league}/ratings")
def ratings(league: str, scope: str = Query("active", pattern="^(active|all|ucl)$")):
    st = get_state(league)
    t = st.predictor.ratings_table()
    keep = team_list(st, scope)
    t = t[t.index.isin(keep)].copy()
    t["attack_mult"] = np.exp(t["attack"])
    t["concede_mult"] = np.exp(-t["defence"])
    t.insert(0, "rank", np.arange(1, len(t) + 1))
    return {"league": st.key, "ratings": records(t.reset_index().rename(columns={"index": "team"}))}


@app.get("/leagues/{league}/form/{team}")
def form(league: str, team: str, window: int = Query(5, ge=2, le=20), last: int = Query(40, ge=5, le=400)):
    st = get_state(league)
    fs = form_series(st.data.matches, team, window=window, elo_history=st.predictor.elo.history_)
    if fs.empty:
        raise HTTPException(404, f"No matches for {team!r} in {st.key}")
    fs = fs.tail(last)
    has_xg = bool(fs["xgf"].notna().any())
    return {"league": st.key, "team": team, "window": window, "has_xg": has_xg,
            "elo_now": clean(st.predictor.elo.rating(team)), "matches": records(fs)}


@app.get("/leagues/{league}/backtest")
def backtest(league: str):
    st = get_state(league)
    if st.backtest is None:
        raise HTTPException(404, f"No backtest for {st.key} on {st.data.mode} data yet. Run: "
                                 f"python -m engine.backtest --league {st.key}"
                                 + (" --sample" if st.data.mode == "sample" else ""))
    return clean(st.backtest)


@app.get("/markets")
def markets():
    return {"single": ["home", "draw", "away", "1X", "X2", "12", "dnb_home", "dnb_away", "btts_yes", "btts_no",
                       "home_clean_sheet", "away_clean_sheet"] + [f"{s}_{l}" for l in OU_LINES for s in ("over", "under")],
            "patterns": ["home_over_1.5 / away_under_0.5 (team totals, .5 lines)", "cs_2-1 (correct score)"],
            "combos": "Join legs with '&', e.g. 'home & btts_yes' or 'over_2.5 & btts_yes'"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    st = get_state(req.league)
    p = st.predictor
    home, away = req.home_team.strip(), req.away_team.strip()
    if home == away:
        raise HTTPException(422, "Home and away teams must differ.")
    known = set(p.goals_model.teams_)
    notes = [f"{t} has no matches in the model window: its strength comes from its prior"
             for t in (home, away) if t not in known]
    when = pd.Timestamp(req.match_date) if req.match_date else p.as_of_
    use_stacker = req.use_stacker and p.stacker is not None
    feats = fixture_features(st.data.matches, home, away, when) if use_stacker else None
    pred = p.predict(home, away, match_date=req.match_date, neutral=req.neutral, features=feats,
                     use_stacker=use_stacker)
    out = pred.to_dict()
    if req.book_odds:
        probs = dict(pred.probabilities)
        try:
            for sel in req.book_odds:
                if sel not in probs:
                    probs[sel] = pred.combo_probability(_split_legs(sel))
            bets = find_value_bets(probs, req.book_odds, **stake_kwargs(st, req))
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc))
        out["value_bets"] = clean([b.__dict__ for b in bets])
    if st.data.mode == "sample":
        notes.append("SAMPLE DATA: invented teams and results. Run the data pipeline for real data.")
    out.update(league=st.key, data_mode=st.data.mode, stacker_used=use_stacker, notes=notes)
    return clean(out)


@app.post("/value")
def value(req: ValueRequest):
    try:
        bets = find_value_bets(req.probabilities, req.book_odds, req.bankroll,
                               req.kelly_multiplier or 0.25, req.max_stake_fraction or 0.05,
                               req.min_edge or 0.0, req.margin_method or "shin", req.commission or 0.0)
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc))
    return {"value_bets": clean([b.__dict__ for b in bets])}


@app.post("/admin/reload")
def admin_reload():
    return {"reloaded": reload_all()}


def _run_update(keys: List[str], seasons: int, force: bool) -> None:
    JOB.update(running=True, started=datetime.now().isoformat(timespec="seconds"), finished=None,
               leagues=keys, result=None, error=None)
    try:
        pipe = Pipeline(HttpClient(force=force), seasons=default_seasons(seasons))
        reports = pipe.run(keys)
        JOB["result"] = {k: {"mode": r.mode, "sources": r.sources, "warnings": r.warnings[:8]} for k, r in reports.items()}
        reload_all()
    except Exception as exc:
        JOB["error"] = f"{exc}\n{traceback.format_exc(limit=3)}"
    finally:
        JOB.update(running=False, finished=datetime.now().isoformat(timespec="seconds"))


@app.post("/admin/update")
def admin_update(leagues: Optional[List[str]] = None, seasons: int = 4, force: bool = False):
    if JOB["running"]:
        raise HTTPException(409, "An update is already running.")
    keys = [k.upper() for k in (leagues or list(LEAGUES)) if k.upper() in LEAGUES]
    threading.Thread(target=_run_update, args=(keys, seasons, force), daemon=True).start()
    return {"started": True, "leagues": keys}


@app.get("/admin/status")
def admin_status():
    return clean(JOB)
