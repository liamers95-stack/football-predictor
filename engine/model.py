"""
engine/model.py
===============

Quantitative core of the football score-prediction app.

Components
----------
DixonColes         Time-weighted Dixon-Coles (1997) bivariate Poisson model fitted by
                   penalised maximum likelihood (scipy L-BFGS-B, analytic gradient).
XGStrengthModel    Same attack/defence/home structure fitted to non-penalty xG with a
                   Poisson quasi-likelihood (xG is continuous, so no tau/rho term).
EloRatings         Dynamic Elo: margin-of-victory multiplier, autocorrelation
                   correction, competition K-weights and between-season regression.
GoalRateStacker    scikit-learn Poisson GLM meta-model. Learns how much to trust the
                   goals model v the xG model, then adds Elo, rolling xG/SCA form and
                   rest days. Trained on walk-forward (out-of-fold) rows from backtest.py.
Probability layer  Scoreline matrix with the DC low-score correction, 1X2, O/U, BTTS,
                   same-game combos, fair odds, margin removal, EV and Kelly staking.
MatchPredictor     Facade used by the backtester, the API and the dashboard.

The model
---------
For home team i against away team j (X = home goals, Y = away goals):

    log(lam) = base + home_adv + attack[i] - defence[j]
    log(mu)  = base            + attack[j] - defence[i]

    P(X=x, Y=y) = tau(x, y) * Poisson(x; lam) * Poisson(y; mu)

    tau(0,0) = 1 - lam*mu*rho      tau(0,1) = 1 + lam*rho
    tau(1,0) = 1 + mu*rho          tau(1,1) = 1 - rho        tau = 1 elsewhere

attack > 0 means a side scores more than league average; defence > 0 means it
concedes less. tau leaves both marginal goal distributions untouched and only
moves probability between 0-0, 1-0, 0-1 and 1-1 (rho < 0 inflates 0-0 and 1-1).

Match k carries a time weight phi_k = exp(-xi * age_k) (age in days) and the
parameters maximise the penalised, weighted pseudo log-likelihood

    sum_k phi_k * log P(x_k, y_k)  -  l2 * sum_i [(attack_i - m_i)^2 + (defence_i - n_i)^2]

The ridge term is a Gaussian prior (sd = 1/sqrt(2*l2)) centred on league average
(m = n = 0), or on `new_team_prior` for sides that join mid-window (promoted teams).
It stabilises teams with few matches and makes the optimum unique. Ratings are
recentred to sum to zero afterwards, which leaves every prediction unchanged.

References
----------
Maher (1982) Modelling association football scores. Statistica Neerlandica 36.
Dixon & Coles (1997) Modelling association football scores and inefficiencies in the
    football betting market. JRSS Series C (Applied Statistics) 46(2).
Shin (1993) Measuring the incidence of insider trading in a market for
    state-contingent claims. Economic Journal 103.
Kelly (1956) A new interpretation of information rate. Bell System Technical Journal.

Demo on a simulated league:   python -m engine.model
"""
from __future__ import annotations

import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import poisson

__all__ = [
    "DixonColes", "XGStrengthModel", "EloRatings", "GoalRateStacker", "ModelConfig",
    "MatchPredictor", "MatchPrediction", "ValueBet",
    "scoreline_matrix", "scoreline_matrices", "collapse_matrix", "market_probabilities",
    "market_probabilities_batch", "combo_probability", "top_scorelines",
    "implied_probabilities", "expected_value", "kelly_fraction", "fair_odds", "find_value_bets",
    "estimate_rho", "dc_tau", "feasible_rho", "time_decay_weights", "half_life_days",
    "simulate_league",
]

log = logging.getLogger(__name__)

# Canonical column names. Step 3's data pipeline maps every source onto these.
DATE, HOME, AWAY = "date", "home_team", "away_team"
HG, AG = "home_goals", "away_goals"
HXG, AXG = "home_xg", "away_xg"
HNPXG, ANPXG = "home_npxg", "away_npxg"
NEUTRAL, COMPETITION, SEASON = "neutral", "competition", "season"

OU_LINES: Tuple[float, ...] = (0.5, 1.5, 2.5, 3.5, 4.5)
SCORE_LABELS: List[str] = ["0", "1", "2", "3", "4", "5+"]
_EPS = 1e-12


# ======================================================================================
# 1. Building blocks: time decay and the Dixon-Coles dependence term
# ======================================================================================

def half_life_days(xi: float) -> float:
    """Days until a match's weight halves under phi(t) = exp(-xi * t)."""
    return math.log(2.0) / xi


def time_decay_weights(dates, as_of, xi: float) -> np.ndarray:
    """Exponential time-decay weights phi(t) = exp(-xi * t), t = days before `as_of`.

    xi is per day: 0.0019 gives a half-life of about a year. Dixon & Coles quoted xi
    per half-week, so divide their value by 3.5 to convert. Treat the default as a
    starting point and tune xi in backtest.py on out-of-sample log-likelihood.
    """
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    age_days = (pd.Timestamp(as_of) - d).dt.total_seconds().to_numpy() / 86_400.0
    if np.any(age_days < 0):
        raise ValueError("Matches dated after `as_of` found: that is look-ahead leakage.")
    return np.exp(-xi * age_days)


def dc_tau(x, y, lam, mu, rho):
    """Dixon-Coles correction factor tau(x, y), vectorised over matches."""
    x, y = np.asarray(x), np.asarray(y)
    lam, mu = np.asarray(lam, dtype=float), np.asarray(mu, dtype=float)
    ones = np.ones(np.broadcast(x, lam).shape)
    return np.select(
        [(x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)],
        [1.0 - lam * mu * rho, 1.0 + lam * rho, 1.0 + mu * rho, (1.0 - rho) * ones],
        default=1.0,
    )


def feasible_rho(rho, lam, mu):
    """Clip rho into [max(-1/lam, -1/mu), min(1/(lam*mu), 1)], where every tau >= 0.

    Inside this interval the corrected grid is a valid probability distribution.
    Without the clip, a fitted rho combined with an extreme mismatch (say lam = 4.5)
    can produce a negative 0-1 probability.
    """
    lam, mu = np.asarray(lam, dtype=float), np.asarray(mu, dtype=float)
    lo = np.maximum(-1.0 / lam, -1.0 / mu)
    hi = np.minimum(1.0 / (lam * mu), 1.0)
    return np.clip(rho, lo, hi)


def estimate_rho(lam, mu, home_goals, away_goals, weights=None,
                 bounds: Tuple[float, float] = (-0.2, 0.2)) -> float:
    """Weighted MLE of rho with the scoring rates held fixed.

    Only tau depends on rho, so this is a 1-D problem and only matches that finished
    0-0, 1-0, 0-1 or 1-1 contribute. Used to recalibrate rho after rates have been
    blended or stacked, where the joint fit's rho no longer strictly applies.
    """
    lam = np.asarray(lam, dtype=float)
    mu = np.asarray(mu, dtype=float)
    x = np.asarray(home_goals, dtype=float)
    y = np.asarray(away_goals, dtype=float)
    w = np.ones_like(lam) if weights is None else np.asarray(weights, dtype=float)

    low = (x <= 1) & (y <= 1)
    if not low.any():
        return 0.0
    lam, mu, x, y, w = lam[low], mu[low], x[low], y[low], w[low]

    # Keep tau > 0 for every observed low score (otherwise the likelihood is -inf).
    lo, hi = float(bounds[0]), float(bounds[1])
    m00, m01, m10 = (x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0)
    if m01.any():
        lo = max(lo, float(np.max(-1.0 / lam[m01])) + 1e-6)
    if m10.any():
        lo = max(lo, float(np.max(-1.0 / mu[m10])) + 1e-6)
    if m00.any():
        hi = min(hi, float(np.min(1.0 / (lam[m00] * mu[m00]))) - 1e-6)
    hi = min(hi, 1.0 - 1e-6)
    if lo >= hi:
        return float(np.clip(0.0, lo, hi))

    def nll(r: float) -> float:
        return -float(np.dot(w, np.log(np.maximum(dc_tau(x, y, lam, mu, r), _EPS))))

    res = minimize_scalar(nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    return float(res.x)


# ======================================================================================
# 2. Dixon-Coles strength model (goals) and its xG twin
# ======================================================================================

@dataclass
class _FitData:
    """Arrays the optimiser works on (built once per fit)."""
    teams: List[str]
    hi: np.ndarray            # home team index per match
    ai: np.ndarray            # away team index per match
    x: np.ndarray             # home target (goals or npxG)
    y: np.ndarray             # away target
    w: np.ndarray             # time decay x optional match weights
    home_flag: np.ndarray     # 1 = normal home match, 0 = neutral venue
    prior_a: np.ndarray       # ridge centre for attack
    prior_d: np.ndarray       # ridge centre for defence
    as_of: pd.Timestamp
    newcomers: List[str]

    def __post_init__(self) -> None:
        self.m00 = (self.x == 0) & (self.y == 0)
        self.m01 = (self.x == 0) & (self.y == 1)
        self.m10 = (self.x == 1) & (self.y == 0)
        self.m11 = (self.x == 1) & (self.y == 1)

    @property
    def n(self) -> int:
        return len(self.teams)


class DixonColes:
    """Time-weighted Dixon-Coles model fitted by penalised maximum likelihood.

    Parameters
    ----------
    xi : float
        Time decay per day (half-life = ln 2 / xi).
    l2_reg : float
        Ridge strength on attack/defence. Equivalent to a Gaussian prior with
        sd = 1/sqrt(2*l2). 0 disables it (sum-to-zero recentring still applies).
    use_dc_adjustment : bool
        Fit the low-score dependence rho (True for goals, False for xG targets).
    rho_bounds : (float, float)
        Search interval for rho.
    new_team_prior : (attack, defence)
        Prior centre for teams first seen more than `new_team_grace_days` after the
        start of the data (promoted sides). Also used for teams never seen at all.
        Promoted teams are usually below league average, hence the negative default.

    Fit is fast (about 50 ms for 1,000 matches) because the gradient is analytic.
    """

    def __init__(self, xi: float = 0.0019, l2_reg: float = 1.0, use_dc_adjustment: bool = True,
                 rho_bounds: Tuple[float, float] = (-0.2, 0.2),
                 new_team_prior: Tuple[float, float] = (-0.2, -0.2),
                 new_team_grace_days: int = 60, max_iter: int = 5000):
        self.xi = float(xi)
        self.l2_reg = float(l2_reg)
        self.use_dc_adjustment = bool(use_dc_adjustment)
        self.rho_bounds = (float(rho_bounds[0]), float(rho_bounds[1]))
        self.new_team_prior = (float(new_team_prior[0]), float(new_team_prior[1]))
        self.new_team_grace_days = int(new_team_grace_days)
        self.max_iter = int(max_iter)

        self.teams_: List[str] = []
        self.attack_: Optional[pd.Series] = None
        self.defence_: Optional[pd.Series] = None
        self.base_: Optional[float] = None
        self.home_adv_: Optional[float] = None
        self.rho_: float = 0.0
        self.as_of_: Optional[pd.Timestamp] = None
        self.newcomers_: List[str] = []
        self.team_priors_: Dict[str, Tuple[float, float]] = {}
        self.team_weight_ = pd.Series(dtype=float)
        self.n_matches_ = 0
        self.effective_n_ = 0.0
        self.loglik_ = float("nan")
        self.converged_ = False
        self.n_iter_ = 0
        self.opt_message_ = ""

    # ------------------------------------------------------------------ fitting
    def fit(self, matches: pd.DataFrame, as_of=None, home_target: str = HG, away_target: str = AG,
            weight_col: Optional[str] = None, warm_start: bool = True,
            team_priors: Optional[Mapping[str, Tuple[float, float]]] = None) -> "DixonColes":
        """Fit on matches dated strictly before `as_of` (default: day after the last match).

        weight_col: optional column of extra match weights (e.g. 0.5 for cup ties),
        multiplied into the time-decay weights.
        warm_start: start from the previous fit's parameters (big speed-up in
        walk-forward backtests where the data changes by one matchweek at a time).
        team_priors: optional {team: (attack, defence)} ridge centres, e.g. derived from
        cross-league Elo. They override the league-average / new-team centres and are
        also used at prediction time for teams with no matches in the window.
        """
        d = self._prepare(matches, as_of, home_target, away_target, weight_col, team_priors)
        bounds = self._bounds(d.n)
        res = minimize(
            self._objective, self._initial_theta(d, warm_start), args=(d,), jac=True,
            method="L-BFGS-B", bounds=bounds,
            options={"maxiter": self.max_iter, "maxfun": 4 * self.max_iter,
                     "ftol": 1e-12, "gtol": 1e-7, "maxcor": 25},
        )
        pg = self._projected_gradient(res.x, res.jac, bounds)
        # L-BFGS-B sometimes reports a line-search stop when it is already at the
        # optimum to machine precision, so judge convergence on the gradient too.
        self.converged_ = bool(res.success) or float(np.max(np.abs(pg))) < 1e-3
        if not self.converged_:
            log.warning("Dixon-Coles fit did not converge: %s (max |grad| %.2e)",
                        res.message, float(np.max(np.abs(pg))))
        self.n_iter_, self.opt_message_ = int(res.nit), str(res.message)
        self._store(res.x, d)
        return self

    def _prepare(self, matches: pd.DataFrame, as_of, home_target: str, away_target: str,
                 weight_col: Optional[str],
                 team_priors: Optional[Mapping[str, Tuple[float, float]]] = None) -> _FitData:
        required = [DATE, HOME, AWAY, home_target, away_target]
        missing = [c for c in required if c not in matches.columns]
        if missing:
            raise KeyError(f"Missing columns {missing}")
        extra = [c for c in (NEUTRAL, weight_col) if c and c in matches.columns]
        df = matches.loc[:, list(dict.fromkeys(required + extra))].copy()
        df[DATE] = pd.to_datetime(df[DATE])
        as_of = pd.Timestamp(as_of) if as_of is not None else df[DATE].max() + pd.Timedelta(days=1)
        df = df[df[DATE] < as_of].dropna(subset=[home_target, away_target])
        if len(df) < 20:
            raise ValueError(f"Only {len(df)} matches before {as_of.date()}: too few to fit.")

        x = df[home_target].to_numpy(dtype=float)
        y = df[away_target].to_numpy(dtype=float)
        if (x < 0).any() or (y < 0).any():
            raise ValueError("Targets must be non-negative.")
        if self.use_dc_adjustment and not (np.allclose(x, np.round(x)) and np.allclose(y, np.round(y))):
            raise ValueError("Dixon-Coles adjustment needs integer goals; use XGStrengthModel for xG.")

        teams = sorted(pd.unique(df[[HOME, AWAY]].to_numpy().ravel()).tolist())
        index = {t: k for k, t in enumerate(teams)}
        w = time_decay_weights(df[DATE], as_of, self.xi)
        if weight_col and weight_col in df.columns:
            w = w * df[weight_col].fillna(1.0).to_numpy(dtype=float)
        home_flag = (1.0 - df[NEUTRAL].fillna(0).astype(float).to_numpy()
                     if NEUTRAL in df.columns else np.ones(len(df)))

        # Teams that first appear well after the start of the window (promoted sides)
        # are shrunk towards `new_team_prior` instead of towards league average.
        appear = pd.concat([df[[DATE, HOME]].set_axis([DATE, "team"], axis=1),
                            df[[DATE, AWAY]].set_axis([DATE, "team"], axis=1)])
        first_seen = appear.groupby("team")[DATE].min()
        cutoff = df[DATE].min() + pd.Timedelta(days=self.new_team_grace_days)
        newcomers = sorted(first_seen.index[first_seen > cutoff].tolist())
        prior_a, prior_d = np.zeros(len(teams)), np.zeros(len(teams))
        for t in newcomers:
            prior_a[index[t]], prior_d[index[t]] = self.new_team_prior
        self.team_priors_ = {str(t): (float(p[0]), float(p[1])) for t, p in (team_priors or {}).items()}
        for t, (pa, pdf) in self.team_priors_.items():
            if t in index:
                prior_a[index[t]], prior_d[index[t]] = pa, pdf

        return _FitData(teams=teams,
                        hi=df[HOME].map(index).to_numpy(dtype=int),
                        ai=df[AWAY].map(index).to_numpy(dtype=int),
                        x=x, y=y, w=w, home_flag=home_flag,
                        prior_a=prior_a, prior_d=prior_d, as_of=as_of, newcomers=newcomers)

    def _n_globals(self) -> int:
        return 3 if self.use_dc_adjustment else 2     # base, home_adv[, rho]

    def _bounds(self, n: int) -> List[Tuple[float, float]]:
        b = [(-4.0, 4.0), (-1.5, 1.5)]
        if self.use_dc_adjustment:
            b.append(self.rho_bounds)
        return b + [(-4.0, 4.0)] * (2 * n)

    def _initial_theta(self, d: _FitData, warm_start: bool) -> np.ndarray:
        """Method-of-moments start: smoothed goals for/against ratios per team."""
        n, wsum = d.n, d.w.sum()
        mean_h = max(float(np.dot(d.w, d.x) / wsum), 0.05)
        mean_a = max(float(np.dot(d.w, d.y) / wsum), 0.05)
        base, home = math.log(mean_a), math.log(mean_h / mean_a)
        avg = 0.5 * (mean_h + mean_a)
        gf = np.bincount(d.hi, d.w * d.x, n) + np.bincount(d.ai, d.w * d.y, n)
        ga = np.bincount(d.hi, d.w * d.y, n) + np.bincount(d.ai, d.w * d.x, n)
        games = np.bincount(d.hi, d.w, n) + np.bincount(d.ai, d.w, n)
        att = np.log((gf + 0.5 * avg) / (games + 0.5) / avg)
        dfn = -np.log((ga + 0.5 * avg) / (games + 0.5) / avg)
        att, dfn = att - att.mean(), dfn - dfn.mean()
        rho = -0.05

        if warm_start and self.attack_ is not None:
            for k, t in enumerate(d.teams):
                if t in self.attack_.index:
                    att[k], dfn[k] = self.attack_[t], self.defence_[t]
            base, home, rho = float(self.base_), float(self.home_adv_), float(self.rho_)

        glob = [base, home] + ([float(np.clip(rho, *self.rho_bounds))] if self.use_dc_adjustment else [])
        return np.concatenate([glob, att, dfn])

    def _split(self, theta: np.ndarray, n: int):
        g = self._n_globals()
        rho = theta[2] if self.use_dc_adjustment else 0.0
        return theta[0], theta[1], rho, theta[g:g + n], theta[g + n:g + 2 * n]

    def _penalty(self, theta: np.ndarray, d: _FitData) -> float:
        _, _, _, att, dfn = self._split(theta, d.n)
        ra, rd = att - d.prior_a, dfn - d.prior_d
        return self.l2_reg * float(ra @ ra + rd @ rd)

    def _objective(self, theta: np.ndarray, d: _FitData) -> Tuple[float, np.ndarray]:
        """Negative penalised weighted log-likelihood and its exact gradient."""
        n, g = d.n, self._n_globals()
        base, home, rho, att, dfn = self._split(theta, n)

        # Linear predictors (log link) and scoring rates.
        eta_h = base + home * d.home_flag + att[d.hi] - dfn[d.ai]
        eta_a = base + att[d.ai] - dfn[d.hi]
        lam, mu = np.exp(eta_h), np.exp(eta_a)

        # Poisson kernel x*log(lam) - lam (+ away side). log(x!) is constant in theta
        # and dropped, which also makes this a valid quasi-likelihood for xG targets.
        ll = d.x * eta_h - lam + d.y * eta_a - mu
        g_h = d.x - lam                                   # d ll / d eta_h
        g_a = d.y - mu                                    # d ll / d eta_a
        g_rho = 0.0

        if self.use_dc_adjustment:
            # log(tau) and its derivatives w.r.t. eta_h, eta_a and rho.
            # d lam / d eta_h = lam and d mu / d eta_a = mu under the log link.
            log_tau = np.zeros_like(lam)
            dlt_h, dlt_a, dlt_r = np.zeros_like(lam), np.zeros_like(lam), np.zeros_like(lam)

            m = d.m00                                     # tau = 1 - lam*mu*rho
            lm = lam[m] * mu[m]
            t = np.maximum(1.0 - lm * rho, _EPS)
            log_tau[m] = np.log(t)
            dlt_h[m] = -lm * rho / t
            dlt_a[m] = -lm * rho / t
            dlt_r[m] = -lm / t

            m = d.m01                                     # tau = 1 + lam*rho
            t = np.maximum(1.0 + lam[m] * rho, _EPS)
            log_tau[m] = np.log(t)
            dlt_h[m] = lam[m] * rho / t
            dlt_r[m] = lam[m] / t

            m = d.m10                                     # tau = 1 + mu*rho
            t = np.maximum(1.0 + mu[m] * rho, _EPS)
            log_tau[m] = np.log(t)
            dlt_a[m] = mu[m] * rho / t
            dlt_r[m] = mu[m] / t

            m = d.m11                                     # tau = 1 - rho
            t11 = max(1.0 - rho, _EPS)
            log_tau[m] = math.log(t11)
            dlt_r[m] = -1.0 / t11

            ll = ll + log_tau
            g_h, g_a = g_h + dlt_h, g_a + dlt_a
            g_rho = float(np.dot(d.w, dlt_r))

        wg_h, wg_a = d.w * g_h, d.w * g_a
        ra, rd = att - d.prior_a, dfn - d.prior_d
        f = -float(np.dot(d.w, ll)) + self.l2_reg * float(ra @ ra + rd @ rd)

        grad = np.empty_like(theta)
        grad[0] = -(wg_h.sum() + wg_a.sum())
        grad[1] = -float(np.dot(wg_h, d.home_flag))
        if self.use_dc_adjustment:
            grad[2] = -g_rho
        # attack_k enters eta_h when k is at home and eta_a when k is away (+1 each);
        # defence_k enters eta_h when k is away and eta_a when k is at home (-1 each).
        grad[g:g + n] = -(np.bincount(d.hi, wg_h, n) + np.bincount(d.ai, wg_a, n)) + 2.0 * self.l2_reg * ra
        grad[g + n:g + 2 * n] = (np.bincount(d.ai, wg_h, n) + np.bincount(d.hi, wg_a, n)) + 2.0 * self.l2_reg * rd
        return f, grad

    @staticmethod
    def _projected_gradient(theta: np.ndarray, grad: np.ndarray, bounds) -> np.ndarray:
        """Zero the gradient components that push into an active bound."""
        g = np.array(grad, dtype=float)
        for i, (lo, hi) in enumerate(bounds):
            if theta[i] <= lo + 1e-10 and g[i] > 0:
                g[i] = 0.0
            if theta[i] >= hi - 1e-10 and g[i] < 0:
                g[i] = 0.0
        return g

    def _store(self, theta: np.ndarray, d: _FitData) -> None:
        base, home, rho, att, dfn = self._split(theta, d.n)

        # Log-likelihood without the ridge term (exact for goals, quasi for xG).
        f, _ = self._objective(theta, d)
        nll = f - self._penalty(theta, d)
        const = float(np.dot(d.w, gammaln(d.x + 1) + gammaln(d.y + 1))) if self.use_dc_adjustment else 0.0
        self.loglik_ = -nll - const

        # Sum-to-zero recentring. Shifting attack by c_a and defence by c_d while
        # moving base by (c_a - c_d) leaves every lam and mu unchanged.
        att, dfn = att.copy(), dfn.copy()
        ca, cd = att.mean(), dfn.mean()
        att -= ca
        dfn -= cd
        self.base_ = float(base + ca - cd)
        self.home_adv_ = float(home)
        self.rho_ = float(rho)
        self.teams_ = list(d.teams)
        self.attack_ = pd.Series(att, index=d.teams, name="attack")
        self.defence_ = pd.Series(dfn, index=d.teams, name="defence")
        self.as_of_ = d.as_of
        self.newcomers_ = list(d.newcomers)
        # Priors were centres on the pre-recentring scale: shift them the same way.
        self.team_priors_ = {t: (pa - ca, pdf - cd) for t, (pa, pdf) in self.team_priors_.items()}
        self.team_weight_ = pd.Series(np.bincount(d.hi, d.w, d.n) + np.bincount(d.ai, d.w, d.n),
                                      index=d.teams, name="weighted_matches")
        self.n_matches_ = len(d.x)
        self.effective_n_ = float(d.w.sum() ** 2 / np.sum(d.w ** 2))   # Kish effective sample size

    # --------------------------------------------------------------- prediction
    def _check_fitted(self) -> None:
        if self.attack_ is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted yet.")

    def predict_rates_arrays(self, home_teams, away_teams, neutral=None) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorised scoring rates (lam, mu). Teams with no matches in the window use
        their entry in `team_priors_` if any, else `new_team_prior`."""
        self._check_fitted()
        home_teams, away_teams = list(home_teams), list(away_teams)
        unknown = (set(home_teams) | set(away_teams)) - set(self.teams_)
        no_prior = sorted(t for t in unknown if t not in self.team_priors_)
        if no_prior:
            log.warning("Unknown teams %s: using new_team_prior %s", no_prior, self.new_team_prior)

        def lookup(series: pd.Series, teams: List[str], which: int) -> np.ndarray:
            vals = np.array(series.reindex(teams).to_numpy(dtype=float), copy=True)
            for k in np.flatnonzero(np.isnan(vals)):
                vals[k] = self.team_priors_.get(teams[k], self.new_team_prior)[which]
            return vals

        ah, dh = lookup(self.attack_, home_teams, 0), lookup(self.defence_, home_teams, 1)
        aa, da = lookup(self.attack_, away_teams, 0), lookup(self.defence_, away_teams, 1)
        hf = np.ones(len(home_teams)) if neutral is None else 1.0 - np.asarray(neutral, dtype=float)
        lam = np.exp(self.base_ + self.home_adv_ * hf + ah - da)
        mu = np.exp(self.base_ + aa - dh)
        return lam, mu

    def predict_rates(self, home: str, away: str, neutral: bool = False) -> Tuple[float, float]:
        lam, mu = self.predict_rates_arrays([home], [away], [neutral])
        return float(lam[0]), float(mu[0])

    def predict_matrix(self, home: str, away: str, neutral: bool = False, max_goals: int = 15) -> np.ndarray:
        lam, mu = self.predict_rates(home, away, neutral)
        return scoreline_matrix(lam, mu, self.rho_ if self.use_dc_adjustment else 0.0, max_goals)

    def ratings(self) -> pd.DataFrame:
        """Attack/defence per team plus goal multipliers v a league-average side."""
        self._check_fitted()
        r = pd.DataFrame({"attack": self.attack_, "defence": self.defence_})
        r["net"] = r["attack"] + r["defence"]
        r["attack_mult"] = np.exp(r["attack"])        # x league-average scoring rate
        r["concede_mult"] = np.exp(-r["defence"])     # x league-average conceding rate
        return r.sort_values("net", ascending=False)

    @property
    def params(self) -> Dict[str, object]:
        self._check_fitted()
        return {"base": self.base_, "home_adv": self.home_adv_, "rho": self.rho_,
                "attack": self.attack_.to_dict(), "defence": self.defence_.to_dict()}


class XGStrengthModel(DixonColes):
    """Attack/defence/home model fitted to (non-penalty) xG instead of goals.

    xG totals are continuous, so this maximises the Poisson quasi-likelihood
    sum w * (y * log(rate) - rate). Its score equations only involve E[y], so the
    rate estimates stay consistent even though xG is not Poisson distributed (it
    is under-dispersed). There is no tau/rho term. Because xG strips out finishing
    and goalkeeping luck it converges on true team strength with far fewer matches
    than goals do. xGA needs no separate model: a team's defence parameter is
    estimated from the xG it concedes.
    """

    def __init__(self, **kwargs):
        kwargs["use_dc_adjustment"] = False
        super().__init__(**kwargs)

    def fit(self, matches: pd.DataFrame, as_of=None, home_target: str = HNPXG,
            away_target: str = ANPXG, weight_col: Optional[str] = None,
            warm_start: bool = True,
            team_priors: Optional[Mapping[str, Tuple[float, float]]] = None) -> "XGStrengthModel":
        return super().fit(matches, as_of, home_target, away_target, weight_col, warm_start, team_priors)


# ======================================================================================
# 3. Dynamic Elo ratings
# ======================================================================================

class EloRatings:
    """Dynamic club Elo with margin-of-victory and competition weighting.

    Expected home score   E = 1 / (1 + 10 ** (-(R_home + H - R_away) / 400))
    Update                R_home += K * c * m * (S - E);  R_away -= the same (zero-sum)

      S  1 / 0.5 / 0 for a home win / draw / loss
      c  competition weight (league 1.0, cups lower, continental higher)
      m  margin-of-victory multiplier (eloratings.net): 1 for a 0 or 1 goal margin,
         1.5 for 2, 1.75 for 3, 1.75 + (N - 3)/8 for N >= 4. For margins of 2+ it is
         scaled by 2.2 / (0.001 * dR_winner + 2.2) (FiveThirtyEight's autocorrelation
         fix) so favourites winning big do not inflate their ratings.

    Between seasons ratings regress towards the mean by `season_regression`. Teams
    first seen after the bootstrap window (promoted sides) start at the
    `new_team_quantile` of current ratings rather than at 1500.
    """

    DEFAULT_COMPETITION_WEIGHTS: Dict[str, float] = {
        "league": 1.0, "domestic_cup": 0.75, "league_cup": 0.6, "continental": 1.2, "friendly": 0.3,
    }

    def __init__(self, k: float = 20.0, home_adv: float = 60.0, init_rating: float = 1500.0,
                 use_mov: bool = True, autocorr_correction: bool = True,
                 competition_weights: Optional[Mapping[str, float]] = None,
                 season_regression: float = 0.2, season_gap_days: int = 60,
                 new_team_quantile: float = 0.2, bootstrap_days: int = 45):
        self.k = float(k)
        self.home_adv = float(home_adv)
        self.init_rating = float(init_rating)
        self.use_mov = bool(use_mov)
        self.autocorr_correction = bool(autocorr_correction)
        self.competition_weights = dict(competition_weights or self.DEFAULT_COMPETITION_WEIGHTS)
        self.season_regression = float(season_regression)
        self.season_gap_days = int(season_gap_days)
        self.new_team_quantile = float(new_team_quantile)
        self.bootstrap_days = int(bootstrap_days)

        self.ratings_ = pd.Series(dtype=float)
        self.history_ = pd.DataFrame()
        self.last_date_: Optional[pd.Timestamp] = None
        self.seeded_: List[str] = []

    @staticmethod
    def expected_score(rating_diff: float) -> float:
        """Expected score of the side with the rating edge `rating_diff` (draw = 0.5)."""
        return 1.0 / (1.0 + 10.0 ** (-rating_diff / 400.0))

    def mov_multiplier(self, goal_diff: int, winner_edge: float) -> float:
        """K multiplier for the margin; winner_edge = winner's rating edge incl. home advantage."""
        if not self.use_mov:
            return 1.0
        gd = abs(int(goal_diff))
        m = 1.0 if gd <= 1 else (1.5 if gd == 2 else 1.75 + (gd - 3) / 8.0)
        if self.autocorr_correction and gd >= 2:
            m *= 2.2 / max(0.001 * winner_edge + 2.2, 0.5)
        return m

    def _seed(self, ratings: Dict[str, float], days_since_start: float) -> float:
        if len(ratings) < 2 or days_since_start <= self.bootstrap_days:
            return self.init_rating
        return float(np.quantile(list(ratings.values()), self.new_team_quantile))

    def _regress(self, ratings: Dict[str, float]) -> None:
        if not ratings:
            return
        mean = float(np.mean(list(ratings.values())))
        for t in ratings:
            ratings[t] = mean + (1.0 - self.season_regression) * (ratings[t] - mean)

    def fit(self, matches: pd.DataFrame, as_of=None,
            initial_ratings: Optional[Mapping[str, float]] = None) -> "EloRatings":
        """Process matches chronologically. Pre-match ratings are kept in `history_`
        (leakage-free features for the stacker), final ratings in `ratings_`.

        initial_ratings: optional {team: rating} used when a team first appears, e.g.
        ClubElo values. This puts every league on one cross-league scale from day one,
        which is what makes Champions League ratings comparable.
        """
        seeds = {str(k): float(v) for k, v in (initial_ratings or {}).items() if pd.notna(v)}
        self.seeded_ = sorted(seeds)
        df = matches.copy()
        df[DATE] = pd.to_datetime(df[DATE])
        if as_of is not None:
            df = df[df[DATE] < pd.Timestamp(as_of)]
        df = df.dropna(subset=[HG, AG]).sort_values(DATE, kind="stable")
        n = len(df)

        neutral = df[NEUTRAL].fillna(0).astype(bool).to_numpy() if NEUTRAL in df.columns else np.zeros(n, bool)
        comp = df[COMPETITION].astype(str).to_numpy() if COMPETITION in df.columns else np.full(n, "league")
        season = df[SEASON].astype(str).to_numpy() if SEASON in df.columns else None
        dates = list(df[DATE])
        homes, aways = df[HOME].to_numpy(), df[AWAY].to_numpy()
        hgs, ags = df[HG].to_numpy(dtype=int), df[AG].to_numpy(dtype=int)

        ratings: Dict[str, float] = {}
        pre_h, pre_a, exp_h = np.empty(n), np.empty(n), np.empty(n)
        for k in range(n):
            if k > 0:
                new_season = (season[k] != season[k - 1]) if season is not None \
                    else (dates[k] - dates[k - 1]).days > self.season_gap_days
                if new_season:
                    self._regress(ratings)
            for team in (homes[k], aways[k]):
                if team not in ratings:
                    ratings[team] = seeds.get(team, None) or self._seed(ratings, (dates[k] - dates[0]).days)

            rh, ra = ratings[homes[k]], ratings[aways[k]]
            edge = rh + (0.0 if neutral[k] else self.home_adv) - ra
            e = self.expected_score(edge)
            pre_h[k], pre_a[k], exp_h[k] = rh, ra, e

            gd = hgs[k] - ags[k]
            s = 1.0 if gd > 0 else (0.5 if gd == 0 else 0.0)
            mult = self.mov_multiplier(gd, edge if gd > 0 else -edge)
            delta = self.k * self.competition_weights.get(comp[k], 1.0) * mult * (s - e)
            ratings[homes[k]] = rh + delta
            ratings[aways[k]] = ra - delta

        self.ratings_ = pd.Series(ratings, dtype=float).sort_values(ascending=False)
        self.history_ = pd.DataFrame({"elo_home_pre": pre_h, "elo_away_pre": pre_a,
                                      "elo_exp_home": exp_h}, index=df.index)
        self.last_date_ = dates[-1] if n else None
        return self

    def rating(self, team: str, as_of=None) -> float:
        """Current rating, with the between-season regression applied if `as_of`
        falls after a season break. Unknown teams get the promoted-team seed."""
        r = self.ratings_.get(team)
        if r is None or pd.isna(r):
            r = self._seed(self.ratings_.to_dict(), float("inf"))
        if (as_of is not None and self.last_date_ is not None
                and (pd.Timestamp(as_of) - self.last_date_).days > self.season_gap_days):
            mean = float(self.ratings_.mean())
            r = mean + (1.0 - self.season_regression) * (r - mean)
        return float(r)

    def rating_edge(self, home: str, away: str, neutral: bool = False, as_of=None) -> float:
        return self.rating(home, as_of) + (0.0 if neutral else self.home_adv) - self.rating(away, as_of)


# ======================================================================================
# 4. ML stacking layer (scikit-learn Poisson GLM)
# ======================================================================================

class GoalRateStacker:
    """Poisson GLM meta-model for goal rates, one row per team per match.

        log E[goals] = b0 + sum_k b_k * f_k

    The features include each base model's log-rate, so the fitted coefficients
    ARE the learned goals-v-xG blend (they need not sum to 1, which also absorbs
    any over-confidence in the base models). Elo, rolling npxG form, SCA, deep
    completions and rest days are layered on top. L2 regularisation (alpha) and
    standardisation keep correlated features stable.

    Train only on out-of-fold rows, where each row's base-model rates came from a
    fit using matches strictly before that match. backtest.py (Step 3) builds them.

    Match-level input columns (anything missing is dropped or imputed):
        home_/away_ + log_rate_goals, log_rate_xg, roll5_npxg_diff, roll10_npxg_diff,
                      roll10_sca_diff, roll10_deep_diff, rest_days
        elo_diff (home perspective, incl. home advantage), neutral, home_goals, away_goals
    """

    TEAM_FEATURES: Tuple[str, ...] = ("log_rate_goals", "log_rate_xg", "roll5_npxg_diff",
                                      "roll10_npxg_diff", "roll5_goals_diff", "roll10_goals_diff",
                                      "roll10_sca_diff", "roll10_deep_diff", "rest_days")
    OPP_FEATURES: Tuple[str, ...] = ("roll10_npxg_diff", "roll10_goals_diff", "roll10_sca_diff",
                                     "roll10_deep_diff", "rest_days")
    SIGNED_FEATURES: Tuple[str, ...] = ("elo_diff",)

    def __init__(self, alpha: float = 1e-3, max_iter: int = 3000, min_coverage: float = 0.5):
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.min_coverage = float(min_coverage)
        self.features_: List[str] = []
        self.pipeline_ = None

    @classmethod
    def candidate_features(cls) -> List[str]:
        return (list(cls.TEAM_FEATURES) + [f"opp_{f}" for f in cls.OPP_FEATURES]
                + list(cls.SIGNED_FEATURES) + ["is_home"])

    @classmethod
    def to_team_rows(cls, matches: pd.DataFrame) -> pd.DataFrame:
        """Match-level frame (home_*/away_* columns) -> two team-level rows per match.
        Rows 0..n-1 are the home sides, rows n..2n-1 the away sides, in match order."""
        n = len(matches)
        neutral = matches[NEUTRAL].fillna(0).to_numpy(dtype=float) if NEUTRAL in matches.columns else np.zeros(n)

        def col(name: str) -> np.ndarray:
            return matches[name].to_numpy(dtype=float) if name in matches.columns else np.full(n, np.nan)

        home = {"match_id": matches.index.to_numpy(), "side": "home", "is_home": 1.0 - neutral}
        away = {"match_id": matches.index.to_numpy(), "side": "away", "is_home": np.zeros(n)}
        for f in cls.TEAM_FEATURES:
            home[f], away[f] = col(f"home_{f}"), col(f"away_{f}")
        for f in cls.OPP_FEATURES:
            home[f"opp_{f}"], away[f"opp_{f}"] = col(f"away_{f}"), col(f"home_{f}")
        for f in cls.SIGNED_FEATURES:
            v = col(f)
            home[f], away[f] = v, -v
        home["goals"], away["goals"] = col(HG), col(AG)
        return pd.concat([pd.DataFrame(home), pd.DataFrame(away)], ignore_index=True)

    def fit(self, team_rows: pd.DataFrame, sample_weight=None) -> "GoalRateStacker":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import PoissonRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        keep = team_rows["goals"].notna().to_numpy()
        rows = team_rows.loc[keep]
        sw = None if sample_weight is None else np.asarray(sample_weight, dtype=float)[keep]
        self.features_ = [f for f in self.candidate_features()
                          if f in rows.columns and rows[f].notna().mean() >= self.min_coverage]
        if "log_rate_goals" not in self.features_:
            raise ValueError("Stacker needs at least the out-of-fold `log_rate_goals` feature.")
        self.pipeline_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       PoissonRegressor(alpha=self.alpha, max_iter=self.max_iter))
        self.pipeline_.fit(rows[self.features_], rows["goals"].to_numpy(dtype=float),
                           poissonregressor__sample_weight=sw)
        return self

    def predict_rate(self, team_rows: pd.DataFrame) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("GoalRateStacker is not fitted yet.")
        return self.pipeline_.predict(team_rows.reindex(columns=self.features_))

    def predict_match(self, match_features: Mapping[str, object]) -> Tuple[float, float]:
        rates = self.predict_rate(self.to_team_rows(pd.DataFrame([dict(match_features)])))
        return float(rates[0]), float(rates[1])

    def coefficients(self) -> pd.Series:
        """Coefficients on standardised features (comparable magnitudes)."""
        glm = self.pipeline_[-1]
        return pd.Series(glm.coef_, index=self.features_).sort_values(key=np.abs, ascending=False)


# ======================================================================================
# 5. Probability layer: scoreline matrix and derived markets
# ======================================================================================

def scoreline_matrices(lam, mu, rho=0.0, max_goals: int = 15) -> np.ndarray:
    """Exact scoreline distributions, shape (n, G, G) with M[k, x, y] = P(home=x, away=y).

    The grid runs to `max_goals` (default 15, where the truncated tail is ~1e-6 even at
    lam = 4). It is renormalised after truncation. rho is clipped per match into its
    feasible region so every cell is a valid probability.
    """
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    if np.any(lam <= 0) or np.any(mu <= 0):
        raise ValueError("Scoring rates must be positive.")
    rho = feasible_rho(np.broadcast_to(np.asarray(rho, dtype=float), lam.shape), lam, mu)
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g, lam[:, None])                  # (n, G)
    pa = poisson.pmf(g, mu[:, None])                   # (n, G)
    m = ph[:, :, None] * pa[:, None, :]                # (n, G, G)
    m[:, 0, 0] *= 1.0 - lam * mu * rho
    m[:, 0, 1] *= 1.0 + lam * rho
    m[:, 1, 0] *= 1.0 + mu * rho
    m[:, 1, 1] *= 1.0 - rho
    m /= m.sum(axis=(1, 2), keepdims=True)
    return m


def scoreline_matrix(lam: float, mu: float, rho: float = 0.0, max_goals: int = 15) -> np.ndarray:
    """Single-match version of `scoreline_matrices` -> (G, G)."""
    return scoreline_matrices([lam], [mu], rho, max_goals)[0]


def collapse_matrix(m: np.ndarray, cap: int = 5) -> np.ndarray:
    """Collapse the full grid to (cap+1)x(cap+1) with a final 'cap+' bucket (6x6 = 0..5+).

    Display only: always derive markets from the full grid, because a 5+ v 5+ cell
    hides whether the match was a home win, draw or away win.
    """
    c = np.zeros((cap + 1, cap + 1))
    c[:cap, :cap] = m[:cap, :cap]
    c[cap, :cap] = m[cap:, :cap].sum(axis=0)
    c[:cap, cap] = m[:cap, cap:].sum(axis=1)
    c[cap, cap] = m[cap:, cap:].sum()
    return c


def market_probabilities_batch(ms: np.ndarray, ou_lines: Sequence[float] = OU_LINES) -> Dict[str, np.ndarray]:
    """Markets derived by summing cells of each exact scoreline matrix (vectorised)."""
    _, g, _ = ms.shape
    goals = np.arange(g)
    lower = np.tril(np.ones((g, g), dtype=bool), -1)        # x > y
    p_home = ms[:, lower].sum(axis=1)
    p_away = ms[:, lower.T].sum(axis=1)
    p_draw = np.einsum("kii->k", ms)
    total = np.add.outer(goals, goals)
    out: Dict[str, np.ndarray] = {
        "home": p_home, "draw": p_draw, "away": p_away,
        "1X": p_home + p_draw, "X2": p_draw + p_away, "12": p_home + p_away,
        # Draw no bet: probability conditional on there being a winner (stake back on a draw)
        "dnb_home": p_home / (p_home + p_away), "dnb_away": p_away / (p_home + p_away),
    }
    for line in ou_lines:
        under = ms[:, total <= math.floor(line)].sum(axis=1)
        out[f"over_{line}"] = 1.0 - under
        out[f"under_{line}"] = under
    out["btts_yes"] = ms[:, 1:, 1:].sum(axis=(1, 2))
    out["btts_no"] = 1.0 - out["btts_yes"]
    out["home_clean_sheet"] = ms[:, :, 0].sum(axis=1)
    out["away_clean_sheet"] = ms[:, 0, :].sum(axis=1)
    return out


def market_probabilities(m: np.ndarray, ou_lines: Sequence[float] = OU_LINES) -> Dict[str, float]:
    return {k: float(v[0]) for k, v in market_probabilities_batch(m[None], ou_lines).items()}


def expected_goals_from_matrix(m: np.ndarray) -> Tuple[float, float]:
    goals = np.arange(m.shape[0])
    return float(m.sum(axis=1) @ goals), float(m.sum(axis=0) @ goals)


def top_scorelines(m: np.ndarray, n: int = 5) -> List[Tuple[str, float]]:
    flat = np.argsort(m, axis=None)[::-1][:n]
    return [(f"{i}-{j}", float(m[i, j])) for i, j in zip(*np.unravel_index(flat, m.shape))]


def _leg_mask(leg: str, g: int) -> np.ndarray:
    """Boolean (G, G) mask of the scorelines on which a single bet leg wins."""
    x, y = np.indices((g, g))
    key = leg.strip().lower()
    simple = {
        "home": x > y, "draw": x == y, "away": x < y,
        "1x": x >= y, "x2": x <= y, "12": x != y,
        "btts_yes": (x > 0) & (y > 0), "btts_no": (x == 0) | (y == 0),
        "home_clean_sheet": y == 0, "away_clean_sheet": x == 0,
    }
    if key in simple:
        return simple[key]
    if mt := re.fullmatch(r"(over|under)_(\d+\.5)", key):
        line = float(mt.group(2))
        return (x + y > line) if mt.group(1) == "over" else (x + y < line)
    if mt := re.fullmatch(r"(home|away)_(over|under)_(\d+\.5)", key):
        goals, line = (x if mt.group(1) == "home" else y), float(mt.group(3))
        return (goals > line) if mt.group(2) == "over" else (goals < line)
    if mt := re.fullmatch(r"cs_(\d+)-(\d+)", key):
        return (x == int(mt.group(1))) & (y == int(mt.group(2)))
    raise ValueError(f"Unknown bet leg {leg!r}. Examples: home, draw, over_2.5, btts_yes, "
                     f"home_over_1.5, away_clean_sheet, cs_2-1")


def combo_probability(m: np.ndarray, legs: Sequence[str]) -> float:
    """Exact probability that every leg wins (same-game combo / bet builder).

    Because the model produces the JOINT scoreline distribution, correlated legs
    such as 'home & btts_yes' or 'over_2.5 & btts_yes' are priced exactly instead
    of multiplying marginal probabilities.
    """
    mask = np.ones(m.shape, dtype=bool)
    for leg in legs:
        mask &= _leg_mask(leg, m.shape[0])
    return float(m[mask].sum())


def _split_legs(selection: str) -> List[str]:
    return [s for s in re.split(r"\s*[&+]\s*", selection) if s]


# ======================================================================================
# 6. Fair odds, margin removal, expected value and Kelly staking
# ======================================================================================

def fair_odds(p: float) -> float:
    """Decimal odds with zero margin: 1 / p."""
    return 1.0 / p if p > 0 else float("inf")


def implied_probabilities(odds: Sequence[float], method: str = "shin") -> Tuple[np.ndarray, float]:
    """Strip the bookmaker margin from one complete market (every outcome priced).

    proportional : scale 1/odds to sum to 1 (spreads the margin evenly)
    power        : p_i = (1/odds_i)^k with k solving sum p_i = 1 (more margin on longshots)
    shin         : Shin (1993) insider-trading model; solves for z in
                   p_i = (sqrt(z^2 + 4(1 - z) pi_i^2 / B) - z) / (2(1 - z)),  B = sum pi_i.
                   Handles favourite-longshot bias; a sensible default.
    Returns (probabilities, overround) where overround = sum(1/odds) - 1.
    """
    o = np.asarray(odds, dtype=float)
    if np.any(o <= 1.0):
        raise ValueError("Decimal odds must all be > 1.0")
    pi = 1.0 / o
    booksum = float(pi.sum())
    overround = booksum - 1.0
    if method == "proportional" or len(pi) < 2 or abs(overround) < 1e-12:
        return pi / booksum, overround
    if method == "power":
        k = brentq(lambda kk: float(np.sum(pi ** kk)) - 1.0, 1e-6, 100.0)
        return pi ** k, overround
    if method == "shin":
        if booksum <= 1.0:                         # no margin to remove (e.g. best-price books)
            return pi / booksum, overround

        def shin_p(z: float) -> np.ndarray:
            return (np.sqrt(z * z + 4.0 * (1.0 - z) * pi * pi / booksum) - z) / (2.0 * (1.0 - z))

        z = brentq(lambda zz: float(shin_p(zz).sum()) - 1.0, 0.0, 0.999)
        p = shin_p(z)
        return p / p.sum(), overround
    raise ValueError(f"Unknown margin method {method!r}")


def expected_value(p_win: float, odds: float, p_push: float = 0.0, commission: float = 0.0) -> float:
    """EV per 1 unit staked. A push returns the stake. Commission is charged on net
    winnings (betting exchanges), so the effective net odds are (odds - 1)(1 - c)."""
    b = (odds - 1.0) * (1.0 - commission)
    return p_win * b - (1.0 - p_win - p_push)


def kelly_fraction(p_win: float, odds: float, p_push: float = 0.0, commission: float = 0.0) -> float:
    """Full-Kelly stake as a fraction of bankroll (maximises expected log growth).

        maximise  p log(1 + b f) + q log(1 - f)   ->   f* = (b p - q) / (b (p + q))

    with b = net odds and q = P(lose). Without pushes p + q = 1 and this reduces to the
    familiar (b p - q) / b. Returns 0 when there is no edge.
    """
    b = (odds - 1.0) * (1.0 - commission)
    q = 1.0 - p_win - p_push
    if b <= 0.0 or p_win <= 0.0:
        return 0.0
    return max((b * p_win - q) / (b * (p_win + q)), 0.0)


@dataclass
class ValueBet:
    selection: str
    model_prob: float                 # model probability (conditional on a winner for DNB)
    fair_odds: float                  # 1 / model_prob
    book_odds: float
    market_prob: Optional[float]      # bookmaker probability after margin removal (full markets only)
    edge: float                       # EV per unit stake: 0.05 means +5%
    kelly_full: float                 # full-Kelly fraction of bankroll
    stake_fraction: float             # after the fractional multiplier and the cap
    stake: float                      # stake_fraction * bankroll
    is_value: bool


MARKET_GROUPS: Dict[str, Tuple[str, ...]] = {
    "1X2": ("home", "draw", "away"),
    "BTTS": ("btts_yes", "btts_no"),
    "DNB": ("dnb_home", "dnb_away"),
    **{f"OU {line}": (f"over_{line}", f"under_{line}") for line in OU_LINES},
}


def find_value_bets(model_probs: Mapping[str, float], book_odds: Mapping[str, float],
                    bankroll: float = 100.0, kelly_multiplier: float = 0.25,
                    max_stake_fraction: float = 0.05, min_edge: float = 0.0,
                    margin_method: str = "shin", commission: float = 0.0) -> List[ValueBet]:
    """Compare model probabilities with bookmaker prices.

    A selection is +EV when p * (odds - 1) - (1 - p) > 0, i.e. odds > fair odds.
    Stakes use FRACTIONAL Kelly (quarter by default) capped at `max_stake_fraction`:
    the model's probabilities are estimates, and full Kelly on a noisy edge
    systematically over-bets. When every outcome of a market is priced, the
    bookmaker's margin-free probability is shown for comparison.
    """
    market_view: Dict[str, float] = {}
    for legs in MARKET_GROUPS.values():
        if all(leg in book_odds for leg in legs):
            probs, _ = implied_probabilities([book_odds[leg] for leg in legs], margin_method)
            market_view.update(zip(legs, map(float, probs)))

    bets: List[ValueBet] = []
    for sel, odds in book_odds.items():
        odds = float(odds)
        if sel in ("dnb_home", "dnb_away"):
            p_win = model_probs["home" if sel == "dnb_home" else "away"]
            p_push = model_probs["draw"]
            p_shown = model_probs[sel]
        else:
            if sel not in model_probs:
                raise KeyError(f"No model probability for selection {sel!r}")
            p_win, p_push = model_probs[sel], 0.0
            p_shown = p_win
        ev = expected_value(p_win, odds, p_push, commission)
        kf = kelly_fraction(p_win, odds, p_push, commission)
        is_value = ev > min_edge and kf > 0.0
        frac = min(kf * kelly_multiplier, max_stake_fraction) if is_value else 0.0
        bets.append(ValueBet(sel, float(p_shown), fair_odds(p_shown), odds, market_view.get(sel),
                             float(ev), float(kf), float(frac), float(frac * bankroll), bool(is_value)))
    return sorted(bets, key=lambda b: b.edge, reverse=True)


# ======================================================================================
# 7. Prediction container and the MatchPredictor facade
# ======================================================================================

@dataclass
class MatchPrediction:
    home_team: str
    away_team: str
    match_date: Optional[pd.Timestamp]
    neutral: bool
    exp_goals_home: float               # final scoring rate lam (expected goals)
    exp_goals_away: float               # final scoring rate mu
    xg_home: Optional[float]            # projected xG from the xG model (incl. expected penalty xG)
    xg_away: Optional[float]
    rho: float
    matrix: np.ndarray                  # exact grid 0..max_goals x 0..max_goals
    probabilities: Dict[str, float]
    components: Dict[str, Optional[float]]
    value_bets: List[ValueBet] = field(default_factory=list)

    @property
    def matrix_6x6(self) -> np.ndarray:
        return collapse_matrix(self.matrix, 5)

    @property
    def fair_odds(self) -> Dict[str, float]:
        return {k: fair_odds(v) for k, v in self.probabilities.items()}

    def top_scorelines(self, n: int = 5) -> List[Tuple[str, float]]:
        return top_scorelines(self.matrix, n)

    def combo_probability(self, legs: Sequence[str]) -> float:
        return combo_probability(self.matrix, legs)

    def selection_probability(self, selection: str) -> float:
        """Probability for a market key ('over_2.5') or a combo ('home & btts_yes', 'cs_2-1')."""
        if selection in self.probabilities:
            return self.probabilities[selection]
        return self.combo_probability(_split_legs(selection))

    def to_dict(self, decimals: int = 4) -> dict:
        """JSON-safe dict for the API."""
        def r(v):
            if v is None:
                return None
            v = float(v)
            return round(v, decimals) if math.isfinite(v) else None

        return {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "match_date": None if self.match_date is None else pd.Timestamp(self.match_date).date().isoformat(),
            "neutral": bool(self.neutral),
            "expected_goals": {"home": r(self.exp_goals_home), "away": r(self.exp_goals_away)},
            "projected_xg": {"home": r(self.xg_home), "away": r(self.xg_away)},
            "rho": r(self.rho),
            "scoreline_matrix": {"labels": SCORE_LABELS, "rows": "home goals", "columns": "away goals",
                                 "probabilities": np.round(self.matrix_6x6, decimals).tolist()},
            "probabilities": {k: r(v) for k, v in self.probabilities.items()},
            "fair_odds": {k: r(v) for k, v in self.fair_odds.items()},
            "top_scorelines": [{"score": s, "probability": r(p)} for s, p in self.top_scorelines(10)],
            "components": {k: r(v) for k, v in self.components.items()},
            "value_bets": [{k: (r(v) if isinstance(v, float) and not isinstance(v, bool) else v)
                            for k, v in asdict(b).items()} for b in self.value_bets],
        }

    def summary(self) -> str:
        """Plain-text report for the terminal."""
        p, fo = self.probabilities, self.fair_odds
        title = f"{self.home_team} v {self.away_team}"
        if self.match_date is not None:
            title += f"   ({pd.Timestamp(self.match_date):%Y-%m-%d})"
        out = [title, "=" * len(title),
               f"Expected goals  {self.exp_goals_home:.2f} : {self.exp_goals_away:.2f}    rho {self.rho:+.3f}"]
        if self.xg_home is not None:
            out.append(f"Projected xG    {self.xg_home:.2f} : {self.xg_away:.2f}")
        out += ["", "Scoreline probability %   (rows = home goals, columns = away goals)",
                "      " + "".join(f"{lab:>7}" for lab in SCORE_LABELS)]
        six = self.matrix_6x6 * 100.0
        for i, lab in enumerate(SCORE_LABELS):
            out.append(f"{lab:>5} " + "".join(f"{v:7.1f}" for v in six[i]))

        def pf(key: str) -> str:
            return f"{p[key] * 100:5.1f}% ({fo[key]:.2f})"

        out += ["",
                f"1X2      Home {pf('home')}  Draw {pf('draw')}  Away {pf('away')}",
                f"O/U 2.5  Over {pf('over_2.5')}  Under {pf('under_2.5')}",
                f"BTTS     Yes  {pf('btts_yes')}  No   {pf('btts_no')}",
                "Top scores  " + ", ".join(f"{s} {q * 100:.1f}%" for s, q in self.top_scorelines(5))]
        if self.value_bets:
            out += ["", f"{'selection':<18}{'model%':>7}{'fair':>7}{'book':>7}{'mkt%':>7}{'EV%':>7}{'stake':>7}"]
            for b in self.value_bets:
                mk = f"{b.market_prob * 100:7.1f}" if b.market_prob is not None else f"{'-':>7}"
                out.append(f"{b.selection:<18}{b.model_prob * 100:7.1f}{b.fair_odds:7.2f}{b.book_odds:7.2f}"
                           f"{mk}{b.edge * 100:7.1f}{b.stake:7.2f}" + ("   <- value" if b.is_value else ""))
        return "\n".join(out)


@dataclass
class ModelConfig:
    """Hyperparameters. Tune xi, l2_reg and goals_weight with backtest.py (Step 3)."""
    xi: float = 0.0019                         # time decay per day (half-life ~365 days)
    xi_xg: Optional[float] = None              # separate decay for the xG model (None = xi)
    l2_reg: float = 1.0                        # ridge on attack/defence
    goals_weight: float = 0.35                 # log-space weight on goals model (rest on xG model)
    rho_bounds: Tuple[float, float] = (-0.2, 0.2)
    new_team_prior: Tuple[float, float] = (-0.2, -0.2)
    new_team_grace_days: int = 60
    default_penalty_xg: float = 0.10           # per team-match, used when only npxG is available
    min_xg_coverage: float = 0.8               # share of last-365-day matches that need xG
    max_goals: int = 15                        # internal grid size (display collapses to 0..5+)
    elo_k: float = 20.0
    elo_home_adv: float = 60.0
    elo_season_regression: float = 0.2
    competition_weights: Optional[Dict[str, float]] = None
    kelly_multiplier: float = 0.25             # quarter Kelly
    max_stake_fraction: float = 0.05           # never stake more than 5% of bankroll
    min_edge: float = 0.0                      # minimum EV to flag a bet
    margin_method: str = "shin"
    commission: float = 0.0                    # exchange commission on net winnings
    # Cross-league mode (Champions League): Elo-informed priors for attack/defence.
    elo_prior: bool = False
    elo_prior_l2: float = 8.0                  # prior sd ~0.25 around the Elo-implied strength
    elo_prior_min_weight: float = 8.0          # teams used to estimate the Elo -> strength slope
    elo_prior_cap: float = 1.0                 # clamp on any prior centre

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "ModelConfig":
        """Build from a (possibly partial) dict, e.g. a tuned config saved by backtest.py."""
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in d.items() if k in known}
        if "rho_bounds" in kw:
            kw["rho_bounds"] = tuple(kw["rho_bounds"])
        if "new_team_prior" in kw:
            kw["new_team_prior"] = tuple(kw["new_team_prior"])
        return cls(**kw)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class MatchPredictor:
    """Ties the engine together.

    Base mode (no training beyond MLE):
        log(lam) = w * log(lam_goals) + (1 - w) * log(lam_npxG + penalty xG)
    i.e. a geometric blend of the Dixon-Coles goals model and the xG model, with rho
    re-estimated for the blended rates. Without xG columns it is pure Dixon-Coles.

    Stacked mode (after backtest.py trains a GoalRateStacker on out-of-fold rows):
    the GLM replaces the fixed blend and adds Elo, rolling form, SCA and rest days.

    Expected match columns: date, home_team, away_team, home_goals, away_goals,
    optionally home_npxg/away_npxg, home_xg/away_xg, neutral, competition, season.
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        c = self.config
        self.goals_model = DixonColes(xi=c.xi, l2_reg=c.l2_reg, use_dc_adjustment=True,
                                      rho_bounds=c.rho_bounds, new_team_prior=c.new_team_prior,
                                      new_team_grace_days=c.new_team_grace_days)
        self.xg_model: Optional[XGStrengthModel] = None
        self._xg_warm: Optional[XGStrengthModel] = None    # last xG model, reused for warm starts
        self.elo = EloRatings(k=c.elo_k, home_adv=c.elo_home_adv,
                              season_regression=c.elo_season_regression,
                              competition_weights=c.competition_weights)
        self.stacker: Optional[GoalRateStacker] = None
        self.stacker_rho_: Optional[float] = None
        self.rho_: Optional[float] = None
        self.xg_source_: Optional[str] = None
        self.pen_home_ = self.pen_away_ = 0.0
        self.as_of_: Optional[pd.Timestamp] = None
        self.last_played_ = pd.Series(dtype="datetime64[ns]")

    # ------------------------------------------------------------------ fitting
    def fit(self, matches: pd.DataFrame, as_of=None,
            initial_elo: Optional[Mapping[str, float]] = None) -> "MatchPredictor":
        """Fit every component on matches strictly before `as_of`.

        initial_elo: optional {team: rating} seeds (ClubElo) for the Elo component.
        With config.elo_prior=True (cross-league mode) the strength models are fitted
        twice: once with league-average priors to learn how Elo maps onto attack and
        defence, then again with each team's ridge centre set from its Elo rating.
        """
        c = self.config
        df = matches.copy()
        df[DATE] = pd.to_datetime(df[DATE])
        as_of = pd.Timestamp(as_of) if as_of is not None else df[DATE].max() + pd.Timedelta(days=1)
        train = df[df[DATE] < as_of].dropna(subset=[HG, AG])
        if initial_elo is not None:
            self.initial_elo_ = dict(initial_elo)
        self.elo.fit(train, as_of=as_of, initial_ratings=getattr(self, "initial_elo_", None))

        self._fit_strength(self.goals_model, train, as_of, HG, AG)

        self.xg_model, self.xg_source_ = None, None
        self.pen_home_ = self.pen_away_ = 0.0
        src = self._xg_columns(train, as_of)
        if src is not None:
            hcol, acol, kind = src
            if self._xg_warm is None:
                self._xg_warm = XGStrengthModel(xi=c.xi_xg or c.xi, l2_reg=c.l2_reg,
                                                new_team_prior=c.new_team_prior,
                                                new_team_grace_days=c.new_team_grace_days)
            self.xg_model = self._fit_strength(self._xg_warm, train.dropna(subset=[hcol, acol]),
                                               as_of, hcol, acol)
            self.xg_source_ = kind
            self.pen_home_, self.pen_away_ = self._penalty_xg(train, as_of, kind)

        if self.xg_model is None:
            self.rho_ = self.goals_model.rho_
        else:
            lam, mu, *_ = self._blend_arrays(train[HOME], train[AWAY], self._neutral(train))
            w = time_decay_weights(train[DATE], as_of, c.xi)
            self.rho_ = estimate_rho(lam, mu, train[HG], train[AG], w, c.rho_bounds)

        self.last_played_ = pd.concat([train.groupby(HOME)[DATE].max(),
                                       train.groupby(AWAY)[DATE].max()]).groupby(level=0).max()
        self.as_of_ = as_of
        return self

    def _fit_strength(self, model: DixonColes, train: pd.DataFrame, as_of: pd.Timestamp,
                      home_target: str, away_target: str) -> DixonColes:
        c = self.config
        model.l2_reg = c.l2_reg
        model.fit(train, as_of=as_of, home_target=home_target, away_target=away_target)
        if c.elo_prior and len(self.elo.ratings_):
            priors = self._elo_priors(model)
            if priors:
                model.l2_reg = c.elo_prior_l2
                model.fit(train, as_of=as_of, home_target=home_target, away_target=away_target,
                          team_priors=priors)
        return model

    def _elo_priors(self, model: DixonColes) -> Dict[str, Tuple[float, float]]:
        """Empirical-Bayes prior centres from Elo.

        On teams with enough weighted matches, regress fitted attack and defence on
        z = (Elo - mean Elo) / 400 (weighted least squares). Every team with an Elo
        rating then gets prior centres (beta_a * z, beta_d * z). Teams with lots of
        data barely move; teams seen in only a handful of matches (e.g. a Champions
        League side from a league we have no data for) lean on their Elo.
        """
        c = self.config
        elo = self.elo.ratings_
        fitted = [t for t in model.teams_ if t in elo.index]
        if len(fitted) < 8:
            return {}
        centre = float(elo.reindex(fitted).mean())
        z_all = (elo - centre) / 400.0
        w = model.team_weight_.reindex(fitted)
        sel = w[w >= c.elo_prior_min_weight].index
        if len(sel) < 8:
            return {}
        z, ww = z_all.reindex(sel).to_numpy(), w.reindex(sel).to_numpy()
        zc = z - np.average(z, weights=ww)
        betas = []
        for series in (model.attack_, model.defence_):
            y = series.reindex(sel).to_numpy()
            yc = y - np.average(y, weights=ww)
            betas.append(float(np.clip(np.sum(ww * zc * yc) / max(np.sum(ww * zc * zc), _EPS), 0.0, 5.0)))
        cap = c.elo_prior_cap
        self.elo_prior_beta_ = tuple(betas)
        return {t: (float(np.clip(betas[0] * z, -cap, cap)), float(np.clip(betas[1] * z, -cap, cap)))
                for t, z in z_all.items()}

    def _xg_columns(self, df: pd.DataFrame, as_of: pd.Timestamp) -> Optional[Tuple[str, str, str]]:
        """Prefer npxG (penalties are noisy and referee-driven), else xG, else none."""
        recent = df[df[DATE] >= as_of - pd.Timedelta(days=365)]
        for h, a, kind in ((HNPXG, ANPXG, "npxg"), (HXG, AXG, "xg")):
            if h in df.columns and a in df.columns and len(recent):
                coverage = recent[[h, a]].notna().all(axis=1).mean()
                if coverage >= self.config.min_xg_coverage:
                    return h, a, kind
                log.info("%s coverage %.0f%% is below threshold: skipping xG model", kind, 100 * coverage)
        return None

    def _penalty_xg(self, df: pd.DataFrame, as_of: pd.Timestamp, kind: str) -> Tuple[float, float]:
        """Expected penalty xG per team-match, added back to npxG rates so the xG model
        and the goals model describe the same quantity (all goals)."""
        if kind == "xg":
            return 0.0, 0.0
        if {HXG, AXG} <= set(df.columns):
            both = df.dropna(subset=[HXG, AXG, HNPXG, ANPXG])
            if len(both) >= 30:
                w = time_decay_weights(both[DATE], as_of, self.config.xi)
                ph = np.average((both[HXG] - both[HNPXG]).clip(lower=0).to_numpy(), weights=w)
                pa = np.average((both[AXG] - both[ANPXG]).clip(lower=0).to_numpy(), weights=w)
                return float(ph), float(pa)
        return self.config.default_penalty_xg, self.config.default_penalty_xg

    @staticmethod
    def _neutral(df: pd.DataFrame) -> np.ndarray:
        return (df[NEUTRAL].fillna(0).astype(bool).to_numpy() if NEUTRAL in df.columns
                else np.zeros(len(df), dtype=bool))

    def _blend_arrays(self, home, away, neutral):
        """-> lam, mu, lam_goals, mu_goals, lam_xg, mu_xg (xG arrays None without an xG model)."""
        lam_g, mu_g = self.goals_model.predict_rates_arrays(home, away, neutral)
        if self.xg_model is None:
            return lam_g, mu_g, lam_g, mu_g, None, None
        lam_x, mu_x = self.xg_model.predict_rates_arrays(home, away, neutral)
        nf = np.asarray(neutral, dtype=bool)
        avg_pen = 0.5 * (self.pen_home_ + self.pen_away_)
        lam_x = lam_x + np.where(nf, avg_pen, self.pen_home_)
        mu_x = mu_x + np.where(nf, avg_pen, self.pen_away_)
        w = self.config.goals_weight
        lam = np.exp(w * np.log(lam_g) + (1.0 - w) * np.log(lam_x))
        mu = np.exp(w * np.log(mu_g) + (1.0 - w) * np.log(mu_x))
        return lam, mu, lam_g, mu_g, lam_x, mu_x

    def set_stacker(self, stacker: GoalRateStacker, rho: float) -> "MatchPredictor":
        """Attach a stacker trained on out-of-fold rows plus the rho re-estimated on its
        out-of-fold rates (backtest.py does both)."""
        self.stacker, self.stacker_rho_ = stacker, float(rho)
        return self

    # --------------------------------------------------------------- prediction
    def _check_fitted(self) -> None:
        if self.as_of_ is None:
            raise RuntimeError("MatchPredictor is not fitted yet.")

    def predict(self, home: str, away: str, match_date=None, neutral: bool = False,
                features: Optional[Mapping[str, float]] = None,
                book_odds: Optional[Mapping[str, float]] = None, bankroll: float = 100.0,
                use_stacker: bool = True) -> MatchPrediction:
        """Full prediction for one fixture.

        features : optional rolling-form features for the stacker, keyed like
                   'home_roll5_npxg_diff', 'away_rest_days' (built by features.py).
        book_odds : decimal odds keyed by market ('home', 'over_2.5', 'btts_yes',
                   'dnb_away', ...) or combos ('home & btts_yes', 'cs_2-1').
        """
        self._check_fitted()
        c = self.config
        if match_date is not None and pd.Timestamp(match_date) < self.as_of_:
            log.warning("Predicting a match dated before the fit's as_of date: results may leak.")

        lam, mu, lam_g, mu_g, lam_x, mu_x = (float(v[0]) if v is not None else None
                                             for v in self._blend_arrays([home], [away], [neutral]))
        when = match_date if match_date is not None else self.as_of_
        edge = self.elo.rating_edge(home, away, neutral, as_of=when)
        components: Dict[str, Optional[float]] = {
            "lam_goals_model": lam_g, "mu_goals_model": mu_g,
            "lam_xg_model": lam_x, "mu_xg_model": mu_x,
            "lam_blend": lam, "mu_blend": mu,
            "elo_home": self.elo.rating(home, when), "elo_away": self.elo.rating(away, when),
            "elo_diff": edge, "elo_exp_home": EloRatings.expected_score(edge),
        }
        rho = float(self.rho_)

        if use_stacker and self.stacker is not None:
            row: Dict[str, object] = {"home_log_rate_goals": math.log(lam_g), "away_log_rate_goals": math.log(mu_g),
                                      "elo_diff": edge, NEUTRAL: int(neutral)}
            if lam_x is not None:
                row.update(home_log_rate_xg=math.log(lam_x), away_log_rate_xg=math.log(mu_x))
            row.update(features or {})
            lam, mu = self.stacker.predict_match(row)
            rho = float(self.stacker_rho_)
            components.update(lam_stacker=lam, mu_stacker=mu)

        m = scoreline_matrix(lam, mu, rho, c.max_goals)
        pred = MatchPrediction(
            home_team=home, away_team=away,
            match_date=None if match_date is None else pd.Timestamp(match_date),
            neutral=bool(neutral), exp_goals_home=lam, exp_goals_away=mu,
            xg_home=lam_x, xg_away=mu_x, rho=float(feasible_rho(rho, lam, mu)),
            matrix=m, probabilities=market_probabilities(m), components=components,
        )
        if book_odds:
            pred.value_bets = self.evaluate_odds(pred, book_odds, bankroll)
        return pred

    def evaluate_odds(self, pred: MatchPrediction, book_odds: Mapping[str, float],
                      bankroll: float = 100.0) -> List[ValueBet]:
        c = self.config
        probs = dict(pred.probabilities)
        for sel in book_odds:
            if sel not in probs:
                probs[sel] = pred.selection_probability(sel)
        return find_value_bets(probs, book_odds, bankroll, c.kelly_multiplier, c.max_stake_fraction,
                               c.min_edge, c.margin_method, c.commission)

    def predict_frame(self, fixtures: pd.DataFrame, use_stacker: bool = True) -> pd.DataFrame:
        """Vectorised predictions for many fixtures (used by the backtester).
        Returns lam, mu and every market probability as p_<market> columns."""
        self._check_fitted()
        neutral = self._neutral(fixtures)
        lam, mu, lam_g, mu_g, lam_x, mu_x = self._blend_arrays(fixtures[HOME], fixtures[AWAY], neutral)
        rho = self.rho_
        if use_stacker and self.stacker is not None:
            mf = fixtures.copy()
            mf["home_log_rate_goals"], mf["away_log_rate_goals"] = np.log(lam_g), np.log(mu_g)
            if lam_x is not None:
                mf["home_log_rate_xg"], mf["away_log_rate_xg"] = np.log(lam_x), np.log(mu_x)
            if "elo_diff" not in mf.columns:
                mf["elo_diff"] = [self.elo.rating_edge(h, a, bool(n), as_of=self.as_of_)
                                  for h, a, n in zip(mf[HOME], mf[AWAY], neutral)]
            rates = self.stacker.predict_rate(GoalRateStacker.to_team_rows(mf))
            lam, mu, rho = rates[:len(mf)], rates[len(mf):], self.stacker_rho_
        ms = scoreline_matrices(lam, mu, rho, self.config.max_goals)
        out = pd.DataFrame({"lam": lam, "mu": mu}, index=fixtures.index)
        for k, v in market_probabilities_batch(ms).items():
            out[f"p_{k}"] = v
        return out

    # ----------------------------------------------------------------- helpers
    def teams(self, active_within_days: Optional[int] = None) -> List[str]:
        self._check_fitted()
        lp = self.last_played_
        if active_within_days is not None:
            lp = lp[lp >= self.as_of_ - pd.Timedelta(days=active_within_days)]
        return sorted(lp.index.tolist())

    def ratings_table(self, active_within_days: Optional[int] = None) -> pd.DataFrame:
        """Per-team ratings from every component. 'attack'/'defence' are a linear blend of
        the goals and xG parameters (an approximation of the log-space rate blend, for ranking)."""
        self._check_fitted()
        t = self.goals_model.ratings()[["attack", "defence"]].add_prefix("goals_")
        if self.xg_model is not None:
            t = t.join(self.xg_model.ratings()[["attack", "defence"]].add_prefix("xg_"), how="left")
            w = self.config.goals_weight
            t["attack"] = w * t["goals_attack"] + (1 - w) * t["xg_attack"].fillna(t["goals_attack"])
            t["defence"] = w * t["goals_defence"] + (1 - w) * t["xg_defence"].fillna(t["goals_defence"])
        else:
            t["attack"], t["defence"] = t["goals_attack"], t["goals_defence"]
        t["net"] = t["attack"] + t["defence"]
        t["elo"] = self.elo.ratings_.reindex(t.index)
        if active_within_days is not None:
            t = t.loc[t.index.isin(self.teams(active_within_days))]
        return t.sort_values("net", ascending=False)

    def save(self, path: str) -> None:
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "MatchPredictor":
        import joblib
        return joblib.load(path)


# ======================================================================================
# 8. Simulator (known ground truth for demos and tests)
# ======================================================================================

def _double_round_robin(teams: List[str], rng: np.random.Generator) -> List[List[Tuple[str, str]]]:
    """Circle-method fixture list: every pair meets home and away once."""
    t = list(teams)
    rng.shuffle(t)
    if len(t) % 2:
        t.append(None)
    n, rounds = len(t), []
    for r in range(n - 1):
        pairs = []
        for i in range(n // 2):
            h, a = t[i], t[n - 1 - i]
            if h is not None and a is not None:
                pairs.append((h, a) if (r + i) % 2 == 0 else (a, h))
        rounds.append(pairs)
        t = [t[0], t[-1]] + t[1:-1]
    return rounds + [[(a, h) for h, a in rnd] for rnd in rounds]


def _simulate_xg(rng: np.random.Generator, rate: float, shot_mean: float = 0.11,
                 concentration: float = 2.0, pen_rate: float = 0.12, pen_xg: float = 0.76):
    """Shot-level (xG, npxG, SCA) for one side whose true scoring rate is `rate`.
    Unbiased for the rate but much less noisy than goals."""
    np_rate = max(rate - pen_rate * pen_xg, 0.05)
    n_shots = rng.poisson(np_rate / shot_mean)
    shot_xg = rng.beta(shot_mean * concentration, (1.0 - shot_mean) * concentration, n_shots)
    npxg = float(shot_xg.sum())
    xg = npxg + pen_xg * rng.poisson(pen_rate)
    sca = int(rng.poisson(1.8 * n_shots + 1.0))
    return round(xg, 3), round(npxg, 3), sca


def simulate_league(n_teams: int = 20, n_seasons: int = 3, start: str = "2023-08-12",
                    base: float = 0.18, home_adv: float = 0.25, rho: float = -0.11,
                    attack_sd: float = 0.25, defence_sd: float = 0.22, drift_sd: float = 0.10,
                    n_promoted: int = 3, seed: int = 7) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Simulate a league with known parameters.

    Scores come from the exact Dixon-Coles distribution. xG is simulated shot by shot
    as a noisy but unbiased measurement of each side's true rate. Strengths drift as
    a random walk, and each season the bottom sides go down and weaker promoted sides
    come up. Returns (matches, truth) with truth on the model's centred scale for the
    final season's teams.
    """
    rng = np.random.default_rng(seed)
    counter = iter(range(1, 10_000))

    def new_team(mean: float = 0.0, sd_a: float = attack_sd, sd_d: float = defence_sd) -> str:
        name = f"Team {next(counter):02d}"
        strength[name] = np.array([rng.normal(mean, sd_a), rng.normal(mean, sd_d)])
        return name

    strength: Dict[str, np.ndarray] = {}
    league = [new_team() for _ in range(n_teams)]
    rows = []
    for s in range(n_seasons):
        season_start = pd.Timestamp(start) + pd.DateOffset(years=s)
        label = f"{season_start.year}-{(season_start.year + 1) % 100:02d}"
        rounds = _double_round_robin(league, rng)
        step_sd = drift_sd / math.sqrt(len(rounds))
        points = dict.fromkeys(league, 0)
        for r, fixtures in enumerate(rounds):
            date = season_start + pd.Timedelta(days=7 * r)
            for team in league:
                strength[team] = strength[team] + rng.normal(0.0, step_sd, 2)
            for h, a in fixtures:
                lam = math.exp(base + home_adv + strength[h][0] - strength[a][1])
                mu = math.exp(base + strength[a][0] - strength[h][1])
                m = scoreline_matrix(lam, mu, rho, max_goals=10)
                hg, ag = divmod(int(rng.choice(m.size, p=m.ravel())), m.shape[1])
                hxg, hnp, hsca = _simulate_xg(rng, lam)
                axg, anp, asca = _simulate_xg(rng, mu)
                rows.append({DATE: date, SEASON: label, HOME: h, AWAY: a, HG: hg, AG: ag,
                             HXG: hxg, AXG: axg, HNPXG: hnp, ANPXG: anp,
                             "home_sca": hsca, "away_sca": asca})
                points[h] += 3 if hg > ag else (1 if hg == ag else 0)
                points[a] += 3 if ag > hg else (1 if hg == ag else 0)
        if s < n_seasons - 1:
            relegated = set(sorted(league, key=points.get)[:n_promoted])
            league = [t for t in league if t not in relegated]
            league += [new_team(-0.2, 0.1, 0.1) for _ in range(n_promoted)]

    att = pd.Series({t: strength[t][0] for t in league})
    dfn = pd.Series({t: strength[t][1] for t in league})
    truth = {"attack": att - att.mean(), "defence": dfn - dfn.mean(),
             "base": base + att.mean() - dfn.mean(), "home_adv": home_adv, "rho": rho}
    return pd.DataFrame(rows), truth


# ======================================================================================
# 9. Demo:  python -m engine.model
# ======================================================================================

def _demo(seed: int = 11) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    matches, truth = simulate_league(seed=seed)
    as_of = matches[DATE].max() + pd.Timedelta(days=1)
    print(f"Simulated league: {len(matches)} matches over {matches[SEASON].nunique()} seasons "
          f"(true home_adv {truth['home_adv']}, true rho {truth['rho']})\n")

    t0 = time.perf_counter()
    model = MatchPredictor().fit(matches, as_of=as_of)
    gm, xm = model.goals_model, model.xg_model
    print(f"Fitted goals model, xG model, Elo and blend rho in {time.perf_counter() - t0:.2f}s "
          f"(goals model: {gm.n_iter_} L-BFGS-B iterations, converged={gm.converged_})")
    print(f"xi = {model.config.xi}/day (half-life {half_life_days(model.config.xi):.0f} days), "
          f"effective sample {gm.effective_n_:.0f} of {gm.n_matches_} matches\n")

    teams = truth["attack"].index

    def corr(est: pd.Series, true: pd.Series) -> float:
        return float(np.corrcoef(est.reindex(teams).to_numpy(), true.to_numpy())[0, 1])

    print("Parameter recovery v simulator truth (correlation, final-season teams)")
    print(f"{'':12}{'goals model':>13}{'xG model':>11}")
    print(f"{'attack':12}{corr(gm.attack_, truth['attack']):13.3f}{corr(xm.attack_, truth['attack']):11.3f}")
    print(f"{'defence':12}{corr(gm.defence_, truth['defence']):13.3f}{corr(xm.defence_, truth['defence']):11.3f}")
    print(f"home_adv  fitted {gm.home_adv_:+.3f}   true {truth['home_adv']:+.3f}")
    print(f"rho       fitted {gm.rho_:+.3f}   true {truth['rho']:+.3f}   (re-estimated on blend: {model.rho_:+.3f})")
    print(f"penalty xG added back per match: home {model.pen_home_:.3f}, away {model.pen_away_:.3f}\n")

    table = model.ratings_table(active_within_days=120)
    print("Top 5 by blended rating")
    print(table.head(5)[["attack", "defence", "net", "elo"]].round(3).to_string(), "\n")

    # A competitive fixture: 4th best at home to the best. Bookmaker odds are faked
    # from the model with noise plus a 5% margin, just to exercise the value finder.
    home, away = table.index[3], table.index[0]
    base_pred = model.predict(home, away)
    rng = np.random.default_rng(seed)
    odds: Dict[str, float] = {}
    for legs in (("home", "draw", "away"), ("over_2.5", "under_2.5"), ("btts_yes", "btts_no")):
        q = np.array([base_pred.probabilities[leg] for leg in legs]) * np.exp(rng.normal(0.0, 0.10, len(legs)))
        q = q / q.sum() * 1.05
        odds.update({leg: round(1.0 / v, 2) for leg, v in zip(legs, q)})
    pred = model.predict(home, away, match_date=as_of, book_odds=odds, bankroll=100.0)
    print(pred.summary(), "\n")

    print("Same-game combos priced from the joint matrix (v naive independence)")
    for legs in (["home", "btts_yes"], ["over_2.5", "btts_yes"], ["away", "under_2.5"]):
        joint = pred.combo_probability(legs)
        naive = float(np.prod([pred.selection_probability(leg) for leg in legs]))
        print(f"  {' & '.join(legs):<22}{joint * 100:6.1f}%  fair {1 / joint:6.2f}   (independent: {naive * 100:5.1f}%)")


if __name__ == "__main__":
    _demo()
