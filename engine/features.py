"""
engine/features.py
==================

Leakage-free rolling features and team form series.

For every match, a team's rolling statistic uses only that team's matches strictly
before it (shift by one, then roll), so the features can feed the stacker inside a
walk-forward backtest without look-ahead. The same definitions are used for
upcoming fixtures, so training and prediction see identical inputs.

Features (prefixed home_/away_ at match level)
    roll5_/roll10_npxg_diff    mean (npxG for - npxG against); falls back to xG when npxG is missing
    roll5_/roll10_goals_diff   mean goal difference
    roll5_/roll10_sca_diff     shot-creating actions differential (only if the data has SCA)
    roll5_/roll10_deep_diff    Understat deep completions differential
    rest_days                  days since the team's previous match in the data (capped at 14)
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from engine.model import AG, ANPXG, AWAY, AXG, COMPETITION, DATE, HG, HNPXG, HOME, HXG, NEUTRAL

WINDOWS: Sequence[int] = (5, 10)
METRICS = ("npxg_diff", "goals_diff", "sca_diff", "deep_diff")
REST_CAP = 14


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(df[name], errors="coerce") if name in df.columns else pd.Series(np.nan, index=df.index)


def team_log(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match ('long' format), sorted by team and date."""
    m = matches.reset_index(drop=True)
    mid = np.arange(len(m))
    real = m["xg_real"].astype(bool) if "xg_real" in m.columns else pd.Series(True, index=m.index)
    hx, ax = _col(m, HXG).where(real), _col(m, AXG).where(real)         # hybrid rows carry goals, not xG
    hn, an = _col(m, HNPXG).fillna(hx), _col(m, ANPXG).fillna(ax)
    neutral = _col(m, NEUTRAL).fillna(0)
    comp = m[COMPETITION] if COMPETITION in m.columns else pd.Series("league", index=m.index)
    sides = []
    for side, team, opp, gf, ga, xgf, xga, nf, na, sf, sa, df_, da in (
        ("home", m[HOME], m[AWAY], _col(m, HG), _col(m, AG), hx, ax, hn, an,
         _col(m, "home_sca"), _col(m, "away_sca"), _col(m, "home_deep"), _col(m, "away_deep")),
        ("away", m[AWAY], m[HOME], _col(m, AG), _col(m, HG), ax, hx, an, hn,
         _col(m, "away_sca"), _col(m, "home_sca"), _col(m, "away_deep"), _col(m, "home_deep")),
    ):
        sides.append(pd.DataFrame({
            "mid": mid, DATE: pd.to_datetime(m[DATE]), "team": team.astype(str), "opp": opp.astype(str),
            "side": side, "venue": np.where(neutral > 0, "N", "H" if side == "home" else "A"),
            "competition": comp.values, "gf": gf.values, "ga": ga.values, "xgf": xgf.values, "xga": xga.values,
            "npxg_diff": (nf - na).values, "goals_diff": (gf - ga).values,
            "sca_diff": (sf - sa).values, "deep_diff": (df_ - da).values,
        }))
    long = pd.concat(sides, ignore_index=True)
    return long.sort_values(["team", DATE, "mid"], kind="stable").reset_index(drop=True)


def add_rolling_features(matches: pd.DataFrame, windows: Sequence[int] = WINDOWS) -> pd.DataFrame:
    """Return a copy of `matches` with home_/away_ rolling features (pre-match only)."""
    long = team_log(matches)
    grp = long.groupby("team", sort=False)
    feats = []
    for metric in METRICS:
        if long[metric].notna().any():
            shifted = grp[metric].shift(1)
            for w in windows:
                name = f"roll{w}_{metric}"
                long[name] = shifted.groupby(long["team"]).transform(
                    lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).mean())
                feats.append(name)
    long["rest_days"] = grp[DATE].diff().dt.days.clip(upper=REST_CAP)
    feats.append("rest_days")

    out = matches.reset_index(drop=True).copy()
    for side in ("home", "away"):
        part = long[long["side"] == side].set_index("mid")[feats].add_prefix(f"{side}_")
        out = out.join(part, how="left")
    out.index = matches.index
    return out


def fixture_features(matches: pd.DataFrame, home: str, away: str, match_date,
                     windows: Sequence[int] = WINDOWS) -> Dict[str, float]:
    """Same features for an upcoming fixture, from matches dated before `match_date`."""
    match_date = pd.Timestamp(match_date)
    hist = matches[pd.to_datetime(matches[DATE]) < match_date]
    long = team_log(hist) if len(hist) else pd.DataFrame(columns=["team", DATE, *METRICS])
    out: Dict[str, float] = {}
    for side, team in (("home", home), ("away", away)):
        t = long[long["team"] == team].sort_values(DATE)
        for metric in METRICS:
            for w in windows:
                tail = pd.to_numeric(t[metric], errors="coerce").tail(w) if len(t) else pd.Series(dtype=float)
                ok = tail.notna().sum() >= max(2, w // 2)
                out[f"{side}_roll{w}_{metric}"] = float(tail.mean()) if ok else float("nan")
        last = t[DATE].max() if len(t) else pd.NaT
        out[f"{side}_rest_days"] = float(min((match_date - last).days, REST_CAP)) if pd.notna(last) else float("nan")
    return out


def form_series(matches: pd.DataFrame, team: str, window: int = 5,
                elo_history: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per-match form for charts: goals, xG and rolling averages (including each match).

    elo_history: optional EloRatings.history_ aligned to `matches` index, to add the
    team's pre-match rating.
    """
    m = matches.reset_index(drop=False).rename(columns={"index": "_orig"})
    long = team_log(m)
    t = long[long["team"] == team].sort_values(DATE).copy()
    if t.empty:
        return pd.DataFrame()
    mp = max(1, window // 2)
    for col in ("gf", "ga", "xgf", "xga"):
        t[f"roll_{col}"] = t[col].rolling(window, min_periods=mp).mean()
    t["result"] = np.select([t["gf"] > t["ga"], t["gf"] == t["ga"]], ["W", "D"], default="L")
    if elo_history is not None and len(elo_history):
        orig = m["_orig"].to_numpy()
        pre_h = elo_history["elo_home_pre"].reindex(orig).to_numpy()
        pre_a = elo_history["elo_away_pre"].reindex(orig).to_numpy()
        t["elo"] = np.where(t["side"] == "home", pre_h[t["mid"]], pre_a[t["mid"]])
    cols = [DATE, "opp", "venue", "competition", "gf", "ga", "xgf", "xga", "result",
            "roll_gf", "roll_ga", "roll_xgf", "roll_xga"] + (["elo"] if "elo" in t.columns else [])
    return t[cols].reset_index(drop=True)
