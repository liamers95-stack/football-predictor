"""
engine/backtest.py
==================

Walk-forward (rolling-origin) evaluation, tuning and stacker training.

For each refit date t (weekly by default) the model is fitted only on matches before
t, then predicts the matches in [t, t + step). Every prediction is therefore made
exactly as it would have been live, with no look-ahead.

Scores (lower is better)
    log-loss   -log p(actual outcome): punishes confident misses hardest
    Brier      sum over H/D/A of (p - outcome)^2
    RPS        ranked probability score: respects the ordering home > draw > away
Each is reported for the model, for the bookmaker closing line after Shin margin
removal (the toughest benchmark: beating it consistently is rare), and for a naive
base-rate forecast. Accuracy is shown for reference only.

Also produced: calibration tables, a value-betting simulation at pre-match prices
with closing-line value (CLV), a tuning grid over xi and the goals/xG blend weight,
and a scikit-learn stacker trained on out-of-fold rows (adopted only if it beats
the blend on a later, untouched holdout period).

Usage
    python -m engine.backtest --league EPL
    python -m engine.backtest --league all --tune --train-stacker
    python -m engine.backtest --league SPL --sample      # on the bundled sample data
Outputs (saved_models/): <LEAGUE>_backtest.json, _oof.csv, _config.json (if tuned),
_stacker.joblib (if adopted).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import replace
from datetime import datetime
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from engine.data_pipeline import LEAGUES, ROOT, load_league_data
from engine.features import add_rolling_features
from engine.model import (AG, AWAY, COMPETITION, DATE, HG, HOME, NEUTRAL, GoalRateStacker, MatchPredictor,
                          ModelConfig, estimate_rho, implied_probabilities, market_probabilities_batch,
                          scoreline_matrices, time_decay_weights)

log = logging.getLogger("engine.backtest")
SAVED_DIR = ROOT / "saved_models"

EUROPE_WEIGHTS = {"league": 1.0, "domestic_cup": 0.75, "continental": 1.2, "friendly": 0.3}


# ======================================================================================
# Configuration per league
# ======================================================================================

def league_config(key: str, use_tuned: bool = True, data_mode: Optional[str] = None) -> ModelConfig:
    """Defaults per league, overlaid with tuned values from saved_models/<key>_config.json.
    Tuned values are only applied to the kind of data they were tuned on (live or sample)."""
    cfg = ModelConfig()
    if LEAGUES[key].cross_league:
        cfg = replace(cfg, elo_prior=True, competition_weights=dict(EUROPE_WEIGHTS))
    path = SAVED_DIR / f"{key}_config.json"
    if use_tuned and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if data_mode is None or saved.get("data_mode", data_mode) == data_mode:
            cfg = ModelConfig.from_dict({**cfg.to_dict(), **saved.get("config", {})})
    return cfg


# ======================================================================================
# Scoring rules
# ======================================================================================

def outcome_index(hg, ag) -> np.ndarray:
    """0 = home win, 1 = draw, 2 = away win."""
    hg, ag = np.asarray(hg), np.asarray(ag)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


def score_1x2(p: np.ndarray, outcome: np.ndarray) -> Dict[str, float]:
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1.0)
    onehot = np.eye(3)[outcome]
    cum_p, cum_o = np.cumsum(p, axis=1)[:, :2], np.cumsum(onehot, axis=1)[:, :2]
    return {
        "log_loss": float(-np.mean(np.log(p[np.arange(len(p)), outcome]))),
        "brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "rps": float(np.mean(np.sum((cum_p - cum_o) ** 2, axis=1) / 2.0)),
        "accuracy": float(np.mean(np.argmax(p, axis=1) == outcome)),
    }


def score_binary(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=float)
    return {"log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "brier": float(np.mean((p - y) ** 2))}


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> List[Dict[str, float]]:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out = []
    for b in range(bins):
        sel = idx == b
        if sel.sum() >= 5:
            out.append({"bin": round(float((edges[b] + edges[b + 1]) / 2), 3), "predicted": float(p[sel].mean()),
                        "observed": float(y[sel].mean()), "n": int(sel.sum())})
    return out


# ======================================================================================
# Walk-forward engine
# ======================================================================================

def walk_forward(matches: pd.DataFrame, config: ModelConfig, start=None, step_days: int = 7,
                 initial_elo: Optional[Mapping[str, float]] = None, eval_mask: Optional[pd.Series] = None,
                 goals_weights: Optional[Sequence[float]] = None, progress: bool = True) -> pd.DataFrame:
    """Out-of-fold predictions. One row per evaluated match per blend weight `w`.

    The model is refitted at each step on data before the step (warm-started, so a
    weekly refit costs milliseconds). For each candidate goals/xG blend weight the
    rho for the blended rates is re-estimated on the training window only.
    """
    df = matches.copy()
    df[DATE] = pd.to_datetime(df[DATE])
    df = df.sort_values(DATE, kind="stable").reset_index(drop=True)
    mask = (eval_mask.reset_index(drop=True) if eval_mask is not None
            else pd.Series(True, index=df.index))
    mask = mask.reindex(df.index).fillna(False).astype(bool)
    start = pd.Timestamp(start) if start is not None else df[DATE].min() + pd.Timedelta(days=365)
    weights = list(goals_weights) if goals_weights else [config.goals_weight]
    predictor = MatchPredictor(config)
    rows: List[pd.DataFrame] = []
    step = pd.Timedelta(days=step_days)

    eval_dates = df.loc[mask & (df[DATE] >= start), DATE]
    if eval_dates.empty:
        raise ValueError("Nothing to evaluate after the start date.")
    t = start
    t_end = df[DATE].max()
    n_refits, t0 = 0, time.time()
    while t <= t_end:
        test = df[(df[DATE] >= t) & (df[DATE] < t + step) & mask]
        if len(test):
            predictor.fit(df, as_of=t, initial_elo=initial_elo)
            n_refits += 1
            neutral = MatchPredictor._neutral(test)
            _, _, lam_g, mu_g, lam_x, mu_x = predictor._blend_arrays(test[HOME], test[AWAY], neutral)
            edges = [predictor.elo.rating_edge(h, a, bool(n), as_of=d)
                     for h, a, n, d in zip(test[HOME], test[AWAY], neutral, test[DATE])]
            base = pd.DataFrame({
                "match_idx": test.index, DATE: test[DATE].values, HOME: test[HOME].values, AWAY: test[AWAY].values,
                HG: test[HG].values, AG: test[AG].values, "lam_goals": lam_g, "mu_goals": mu_g,
                "lam_xg": lam_x if lam_x is not None else np.nan, "mu_xg": mu_x if mu_x is not None else np.nan,
                "elo_diff": edges, NEUTRAL: neutral.astype(int), "refit_date": t,
            })
            for c in ("odds_home", "odds_draw", "odds_away", "odds_close_home", "odds_close_draw",
                      "odds_close_away", "odds_over25", "odds_under25", "odds_close_over25",
                      "odds_close_under25", COMPETITION, "season"):
                if c in test.columns:
                    base[c] = test[c].values

            train = df[df[DATE] < t]
            if lam_x is not None:
                tr_neutral = MatchPredictor._neutral(train)
                _, _, tlg, tmg, tlx, tmx = predictor._blend_arrays(train[HOME], train[AWAY], tr_neutral)
                tw = time_decay_weights(train[DATE], t, config.xi)
            for w in weights:
                if lam_x is None:
                    lam, mu, rho = lam_g, mu_g, predictor.goals_model.rho_
                else:
                    lam = np.exp(w * np.log(lam_g) + (1 - w) * np.log(lam_x))
                    mu = np.exp(w * np.log(mu_g) + (1 - w) * np.log(mu_x))
                    tl = np.exp(w * np.log(tlg) + (1 - w) * np.log(tlx))
                    tm = np.exp(w * np.log(tmg) + (1 - w) * np.log(tmx))
                    rho = estimate_rho(tl, tm, train[HG], train[AG], tw, config.rho_bounds)
                mk = market_probabilities_batch(scoreline_matrices(lam, mu, rho, config.max_goals))
                rows.append(base.assign(w=w, lam=lam, mu=mu, rho=rho, p_home=mk["home"], p_draw=mk["draw"],
                                        p_away=mk["away"], p_over25=mk["over_2.5"], p_btts=mk["btts_yes"]))
            if progress and n_refits % 20 == 0:
                log.info("  %d refits, up to %s (%.0fs)", n_refits, t.date(), time.time() - t0)
        t += step
    out = pd.concat(rows, ignore_index=True)
    out["outcome"] = outcome_index(out[HG], out[AG])
    out["over25"] = (out[HG] + out[AG] > 2).astype(int)
    out["btts"] = ((out[HG] > 0) & (out[AG] > 0)).astype(int)
    log.info("Walk-forward: %d refits, %d predictions in %.1fs", n_refits, out["match_idx"].nunique(), time.time() - t0)
    return out


# ======================================================================================
# Evaluation
# ======================================================================================

def _devig_rows(odds: np.ndarray, method: str = "shin") -> np.ndarray:
    out = np.full(odds.shape, np.nan)
    for i, row in enumerate(odds):
        if np.all(np.isfinite(row)) and np.all(row > 1.0):
            out[i] = implied_probabilities(row, method)[0]
    return out


def evaluate(oof: pd.DataFrame, naive_rates: Optional[Sequence[float]] = None) -> Dict[str, object]:
    """Scores for one blend weight's out-of-fold predictions."""
    p = oof[["p_home", "p_draw", "p_away"]].to_numpy()
    y = oof["outcome"].to_numpy()
    res: Dict[str, object] = {
        "n": int(len(oof)), "from": str(oof[DATE].min().date()), "to": str(oof[DATE].max().date()),
        "model": {"1x2": score_1x2(p, y), "over25": score_binary(oof["p_over25"], oof["over25"]),
                  "btts": score_binary(oof["p_btts"], oof["btts"])},
    }
    if naive_rates is not None:
        q = np.tile(np.asarray(naive_rates, dtype=float), (len(oof), 1))
        res["naive"] = {"1x2": score_1x2(q, y)}

    # Bookmaker closing line (falls back to pre-match prices), same matches only.
    close_cols = ["odds_close_home", "odds_close_draw", "odds_close_away"]
    pre_cols = ["odds_home", "odds_draw", "odds_away"]
    odds = None
    for cols in (close_cols, pre_cols):
        if all(c in oof.columns for c in cols) and oof[cols].notna().all(axis=1).mean() > 0.5:
            odds, res["market_source"] = oof[cols].to_numpy(dtype=float), cols[0]
            break
    if odds is not None:
        mkt = _devig_rows(odds)
        ok = np.isfinite(mkt).all(axis=1)
        if ok.sum() >= 30:
            res["market"] = {"n": int(ok.sum()), "1x2": score_1x2(mkt[ok], y[ok]),
                             "model_same_matches": score_1x2(p[ok], y[ok])}
    return res


def simulate_betting(oof: pd.DataFrame, min_edge: float = 0.03, kelly_multiplier: float = 0.25,
                     max_stake: float = 0.05) -> Dict[str, float]:
    """Bet every selection with EV > min_edge at the pre-match price.

    Reports flat-stake ROI (1 unit per bet), closing-line value (pre-match odds v
    closing odds: positive on average is the best sign of a real edge), and the
    bankroll path of fractional Kelly staking.
    """
    sels = [("p_home", "odds_home", "odds_close_home", lambda r: r["outcome"] == 0),
            ("p_draw", "odds_draw", "odds_close_draw", lambda r: r["outcome"] == 1),
            ("p_away", "odds_away", "odds_close_away", lambda r: r["outcome"] == 2),
            ("p_over25", "odds_over25", "odds_close_over25", lambda r: r["over25"] == 1),
            ("p_under25", "odds_under25", "odds_close_under25", lambda r: r["over25"] == 0)]
    df = oof.sort_values(DATE).assign(p_under25=lambda d: 1 - d["p_over25"])
    bets = []
    for _, r in df.iterrows():
        for pcol, ocol, ccol, won in sels:
            o = r.get(ocol)
            if o is None or not np.isfinite(o) or o <= 1.0:
                continue
            ev = r[pcol] * o - 1.0
            if ev <= min_edge:
                continue
            b = o - 1.0
            kelly = max((b * r[pcol] - (1 - r[pcol])) / b, 0.0)
            close = r.get(ccol)
            bets.append({"date": r[DATE], "ev": ev, "odds": o, "won": bool(won(r)),
                         "frac": min(kelly * kelly_multiplier, max_stake),
                         "clv": (o / close - 1.0) if close is not None and np.isfinite(close) and close > 1 else np.nan})
    if not bets:
        return {"n_bets": 0}
    b = pd.DataFrame(bets)
    profit = np.where(b["won"], b["odds"] - 1.0, -1.0)
    bank, peak, dd = 1.0, 1.0, 0.0
    for _, day in b.groupby("date"):             # stakes on the same day are placed together
        stake = day["frac"].to_numpy() * bank
        bank += float(np.sum(np.where(day["won"], stake * (day["odds"] - 1), -stake)))
        peak = max(peak, bank)
        dd = max(dd, 1 - bank / peak)
    return {"n_bets": int(len(b)), "hit_rate": float(b["won"].mean()), "avg_odds": float(b["odds"].mean()),
            "avg_model_edge": float(b["ev"].mean()), "flat_roi": float(profit.mean()),
            "avg_clv": float(b["clv"].mean()) if b["clv"].notna().any() else None,
            "kelly_final_bankroll": float(bank), "kelly_max_drawdown": float(dd)}


# ======================================================================================
# Stacker training
# ======================================================================================

def stacker_rows(oof_w: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Match-level frame the stacker expects, from out-of-fold base rates + rolling features."""
    f = features.loc[oof_w["match_idx"].to_numpy()].reset_index(drop=True)
    rows = pd.DataFrame({
        "home_log_rate_goals": np.log(oof_w["lam_goals"].to_numpy()),
        "away_log_rate_goals": np.log(oof_w["mu_goals"].to_numpy()),
        "home_log_rate_xg": np.log(oof_w["lam_xg"].to_numpy()), "away_log_rate_xg": np.log(oof_w["mu_xg"].to_numpy()),
        "elo_diff": oof_w["elo_diff"].to_numpy(), NEUTRAL: oof_w[NEUTRAL].to_numpy(),
        HG: oof_w[HG].to_numpy(), AG: oof_w[AG].to_numpy(),
    })
    feat_cols = [c for c in f.columns if c.startswith(("home_roll", "away_roll", "home_rest", "away_rest"))]
    return pd.concat([rows, f[feat_cols].reset_index(drop=True)], axis=1)


def _stacked_probs(st: GoalRateStacker, rows: pd.DataFrame, rho: float, max_goals: int) -> np.ndarray:
    rates = st.predict_rate(GoalRateStacker.to_team_rows(rows))
    n = len(rows)
    mk = market_probabilities_batch(scoreline_matrices(rates[:n], rates[n:], rho, max_goals))
    return np.column_stack([mk["home"], mk["draw"], mk["away"]])


def train_stacker(oof_w: pd.DataFrame, matches_sorted: pd.DataFrame, config: ModelConfig,
                  holdout_frac: float = 0.3, min_gain: float = 0.002, min_rows: int = 500,
                  min_holdout: int = 150):
    """Fit the GLM stacker on the earlier OOF rows, test on the later ones, then refit on all.
    Returns (stacker, rho, report). Adopted only if there is enough data (min_rows
    out-of-fold matches, min_holdout in the test period) and the holdout log-loss
    improves by at least min_gain; small holdouts make that comparison pure noise."""
    if len(oof_w) < min_rows:
        raise ValueError(f"only {len(oof_w)} out-of-fold matches (need {min_rows}) to train a stacker")
    feats = add_rolling_features(matches_sorted)
    rows = stacker_rows(oof_w.reset_index(drop=True), feats)
    order = np.argsort(oof_w[DATE].to_numpy(), kind="stable")
    rows, oof_sorted = rows.iloc[order].reset_index(drop=True), oof_w.iloc[order].reset_index(drop=True)
    cut = int(len(rows) * (1 - holdout_frac))
    train, test = rows.iloc[:cut], rows.iloc[cut:]

    st = GoalRateStacker().fit(GoalRateStacker.to_team_rows(train))
    tr_rates = st.predict_rate(GoalRateStacker.to_team_rows(train))
    rho = estimate_rho(tr_rates[:len(train)], tr_rates[len(train):], train[HG], train[AG], None, config.rho_bounds)
    y = outcome_index(test[HG], test[AG])
    ll_stack = score_1x2(_stacked_probs(st, test, rho, config.max_goals), y)["log_loss"]
    ll_blend = score_1x2(oof_sorted.iloc[cut:][["p_home", "p_draw", "p_away"]].to_numpy(), y)["log_loss"]

    final = GoalRateStacker().fit(GoalRateStacker.to_team_rows(rows))
    all_rates = final.predict_rate(GoalRateStacker.to_team_rows(rows))
    rho_all = estimate_rho(all_rates[:len(rows)], all_rates[len(rows):], rows[HG], rows[AG], None, config.rho_bounds)
    report = {"holdout_from": str(oof_sorted[DATE].iloc[cut].date()), "holdout_n": int(len(test)),
              "holdout_logloss_blend": ll_blend, "holdout_logloss_stacker": ll_stack,
              "adopted": bool(ll_blend - ll_stack >= min_gain and len(test) >= min_holdout), "rho": rho_all,
              "features": final.features_,
              "coefficients": {k: round(float(v), 4) for k, v in final.coefficients().items()}}
    return final, rho_all, report


# ======================================================================================
# Orchestration
# ======================================================================================

def run_backtest(key: str, tune: bool = False, train_stacker_flag: bool = False, prefer: str = "auto",
                 start: Optional[str] = None, xi_grid: Sequence[float] = (0.0010, 0.0015, 0.0019, 0.0025, 0.0035),
                 weight_grid: Sequence[float] = (0.0, 0.2, 0.35, 0.5, 0.7, 1.0)) -> Dict[str, object]:
    data = load_league_data(key, prefer=prefer)
    matches = data.matches.sort_values(DATE, kind="stable").reset_index(drop=True)
    spec = LEAGUES[key]
    cfg = league_config(key, use_tuned=not tune, data_mode=data.mode)
    eval_mask = (matches[COMPETITION] == "continental") if spec.cross_league else None
    if start is None:
        start = matches[DATE].min() + pd.Timedelta(days=365)
    seeds = data.seeds or None
    has_xg = MatchPredictor(cfg)._xg_columns(matches, matches[DATE].max()) is not None
    weights = list(weight_grid) if (tune and has_xg) else [cfg.goals_weight]
    pre = matches[matches[DATE] < pd.Timestamp(start)]
    naive = np.bincount(outcome_index(pre[HG], pre[AG]), minlength=3) / max(len(pre), 1) if len(pre) else None

    log.info("[%s] backtest from %s (%s data, xG=%s)", key, pd.Timestamp(start).date(), data.mode, has_xg)
    tuning = []
    best_xi = cfg.xi
    if tune:
        best = (math.inf, cfg.xi, cfg.goals_weight)
        for xi in xi_grid:
            oof = walk_forward(matches, replace(cfg, xi=xi), start, initial_elo=seeds, eval_mask=eval_mask,
                               goals_weights=weights, progress=False)
            for w, g in oof.groupby("w"):
                ll = score_1x2(g[["p_home", "p_draw", "p_away"]].to_numpy(), g["outcome"].to_numpy())["log_loss"]
                tuning.append({"xi": xi, "goals_weight": float(w), "log_loss": ll})
                if ll < best[0]:
                    best = (ll, xi, float(w))
            log.info("[%s] xi=%.4f best so far: %s", key, xi, best)
        best_xi = best[1]
        cfg = replace(cfg, xi=best[1], goals_weight=best[2])
        SAVED_DIR.mkdir(parents=True, exist_ok=True)
        (SAVED_DIR / f"{key}_config.json").write_text(json.dumps({
            "config": {"xi": best[1], "goals_weight": best[2]}, "log_loss": best[0],
            "tuned_at": datetime.now().isoformat(timespec="seconds"), "data_mode": data.mode}, indent=2))

    oof = walk_forward(matches, cfg, start, initial_elo=seeds, eval_mask=eval_mask)
    result: Dict[str, object] = {
        "league": key, "data_mode": data.mode, "run_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"xi": cfg.xi, "goals_weight": cfg.goals_weight, "l2_reg": cfg.l2_reg,
                   "elo_prior": cfg.elo_prior, "xg_model": has_xg},
        "metrics": evaluate(oof, naive),
        "calibration": {
            "home": calibration_table(oof["p_home"], oof["outcome"] == 0),
            "draw": calibration_table(oof["p_draw"], oof["outcome"] == 1),
            "away": calibration_table(oof["p_away"], oof["outcome"] == 2),
            "over25": calibration_table(oof["p_over25"], oof["over25"]),
        },
        "betting": simulate_betting(oof),
        "tuning": tuning, "tuned_xi": best_xi if tune else None,
    }
    if train_stacker_flag:
        try:
            st, rho, rep = train_stacker(oof, matches, cfg)
            result["stacker"] = rep
            if rep["adopted"]:
                import joblib
                SAVED_DIR.mkdir(parents=True, exist_ok=True)
                joblib.dump({"stacker": st, "rho": rho, "data_mode": data.mode},
                            SAVED_DIR / f"{key}_stacker.joblib")
            else:
                (SAVED_DIR / f"{key}_stacker.joblib").unlink(missing_ok=True)
        except Exception as exc:                       # stacker is optional: never block the report
            result["stacker"] = {"error": str(exc), "adopted": False}
            (SAVED_DIR / f"{key}_stacker.joblib").unlink(missing_ok=True)

    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    oof.to_csv(SAVED_DIR / f"{key}_oof.csv", index=False)
    (SAVED_DIR / f"{key}_backtest.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def _print_summary(res: Mapping[str, object]) -> None:
    m = res["metrics"]
    mod = m["model"]["1x2"]
    print(f"\n{res['league']}  ({res['data_mode']} data)  {m['from']} to {m['to']}  n={m['n']}")
    print(f"  config: xi={res['config']['xi']}  goals_weight={res['config']['goals_weight']}  xG={res['config']['xg_model']}")
    print(f"  {'':22}{'log-loss':>10}{'Brier':>9}{'RPS':>9}{'acc':>8}")
    print(f"  {'model':22}{mod['log_loss']:10.4f}{mod['brier']:9.4f}{mod['rps']:9.4f}{mod['accuracy']:8.3f}")
    if "market" in m:
        mk, same = m["market"]["1x2"], m["market"]["model_same_matches"]
        print(f"  {'model (odds subset)':22}{same['log_loss']:10.4f}{same['brier']:9.4f}{same['rps']:9.4f}{same['accuracy']:8.3f}")
        print(f"  {'bookmaker (de-vigged)':22}{mk['log_loss']:10.4f}{mk['brier']:9.4f}{mk['rps']:9.4f}{mk['accuracy']:8.3f}")
    if "naive" in m:
        nv = m["naive"]["1x2"]
        print(f"  {'naive base rates':22}{nv['log_loss']:10.4f}{nv['brier']:9.4f}{nv['rps']:9.4f}{nv['accuracy']:8.3f}")
    o, b = m["model"]["over25"], m["model"]["btts"]
    print(f"  O/U 2.5 log-loss {o['log_loss']:.4f}  BTTS log-loss {b['log_loss']:.4f}")
    bet = res["betting"]
    if bet.get("n_bets"):
        clv = f"{100 * bet['avg_clv']:+.1f}%" if bet.get("avg_clv") is not None else "n/a"
        print(f"  value bets: {bet['n_bets']}  flat ROI {100 * bet['flat_roi']:+.1f}%  avg CLV {clv}  "
              f"quarter-Kelly bankroll x{bet['kelly_final_bankroll']:.2f} (max drawdown {100 * bet['kelly_max_drawdown']:.0f}%)")
    if res.get("stacker"):
        s = res["stacker"]
        if "error" in s:
            print(f"  stacker: failed ({s['error']})")
        else:
            print(f"  stacker holdout log-loss {s['holdout_logloss_stacker']:.4f} v blend "
                  f"{s['holdout_logloss_blend']:.4f}: {'ADOPTED' if s['adopted'] else 'not adopted'}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Walk-forward backtest")
    parser.add_argument("--league", default="EPL", help="EPL, CHAMP, SPL, UCL or all")
    parser.add_argument("--tune", action="store_true", help="grid-search xi and the goals/xG blend weight")
    parser.add_argument("--train-stacker", action="store_true", help="train the scikit-learn GLM stacker")
    parser.add_argument("--sample", action="store_true", help="use the bundled synthetic sample data")
    parser.add_argument("--start", default=None, help="first evaluation date, YYYY-MM-DD")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    keys = list(LEAGUES) if args.league.lower() == "all" else [args.league.upper()]
    for key in keys:
        res = run_backtest(key, tune=args.tune, train_stacker_flag=args.train_stacker,
                           prefer="sample" if args.sample else "auto", start=args.start)
        _print_summary(res)


if __name__ == "__main__":
    main()
