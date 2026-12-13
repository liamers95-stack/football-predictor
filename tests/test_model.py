"""Maths checks for engine/model.py.   Run:  pytest -q"""
import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from engine.model import (
    AG, AWAY, DATE, HG, HOME, OU_LINES,
    DixonColes, EloRatings, GoalRateStacker, MatchPredictor, XGStrengthModel,
    collapse_matrix, combo_probability, estimate_rho, expected_value,
    implied_probabilities, kelly_fraction, market_probabilities, scoreline_matrix,
    simulate_league, time_decay_weights,
)
from engine.model import expected_goals_from_matrix


@pytest.fixture(scope="module")
def league():
    return simulate_league(seed=3)


def central_diff(f, theta, h=1e-6):
    g = np.zeros_like(theta)
    for i in range(len(theta)):
        e = np.zeros_like(theta)
        e[i] = h
        g[i] = (f(theta + e) - f(theta - e)) / (2 * h)
    return g


# ----------------------------------------------------------------- scoreline matrix
def test_matrix_is_normalised_and_tau_preserves_marginals():
    lam, mu, rho = 1.7, 1.1, -0.13
    m = scoreline_matrix(lam, mu, rho, max_goals=25)
    g = np.arange(26)
    assert m.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(m.sum(axis=1), poisson.pmf(g, lam), atol=1e-12)
    np.testing.assert_allclose(m.sum(axis=0), poisson.pmf(g, mu), atol=1e-12)
    indep = scoreline_matrix(lam, mu, 0.0, max_goals=25)
    assert m[0, 0] > indep[0, 0] and m[1, 1] > indep[1, 1]      # rho < 0 inflates 0-0, 1-1
    assert m[1, 0] < indep[1, 0] and m[0, 1] < indep[0, 1]      # ... and deflates 1-0, 0-1


def test_rho_is_clipped_so_probabilities_stay_valid():
    m = scoreline_matrix(6.0, 0.4, -0.25)       # unclipped tau(0,1) = 1 + 6 * -0.25 < 0
    assert (m >= 0).all() and m.sum() == pytest.approx(1.0)


def test_markets_are_consistent():
    m = scoreline_matrix(1.5, 1.2, -0.1)
    p = market_probabilities(m)
    assert p["home"] + p["draw"] + p["away"] == pytest.approx(1.0)
    for line in OU_LINES:
        assert p[f"over_{line}"] + p[f"under_{line}"] == pytest.approx(1.0)
    assert p["btts_yes"] + p["btts_no"] == pytest.approx(1.0)
    assert p["dnb_home"] == pytest.approx(p["home"] / (p["home"] + p["away"]))
    six = collapse_matrix(m)
    assert six.shape == (6, 6) and six.sum() == pytest.approx(1.0)
    eh, ea = expected_goals_from_matrix(m)
    assert eh == pytest.approx(1.5, abs=1e-6) and ea == pytest.approx(1.2, abs=1e-6)
    brute_under = sum(m[x, y] for x in range(16) for y in range(16) if x + y <= 2)
    assert p["under_2.5"] == pytest.approx(brute_under)


def test_combo_probability_matches_brute_force():
    m = scoreline_matrix(1.6, 1.1, -0.1)
    p = market_probabilities(m)
    assert combo_probability(m, ["home", "away"]) == 0.0
    assert combo_probability(m, ["btts_yes"]) == pytest.approx(p["btts_yes"])
    brute = sum(m[x, y] for x in range(16) for y in range(16) if x > y and y > 0)
    assert combo_probability(m, ["home", "btts_yes"]) == pytest.approx(brute)
    assert combo_probability(m, ["cs_2-1"]) == pytest.approx(m[2, 1])
    assert combo_probability(m, ["home_over_1.5"]) == pytest.approx(m[2:, :].sum())


# ----------------------------------------------------------------- estimation
@pytest.mark.parametrize("model_cls,targets", [(DixonColes, ("home_goals", "away_goals")),
                                               (XGStrengthModel, ("home_npxg", "away_npxg"))])
def test_analytic_gradient_matches_finite_differences(league, model_cls, targets):
    matches, _ = league
    model = model_cls(xi=0.002, l2_reg=0.7)
    data = model._prepare(matches, None, targets[0], targets[1], None)
    rng = np.random.default_rng(0)
    theta = model._initial_theta(data, warm_start=False)
    theta = theta + rng.normal(0, 0.05, theta.size)
    if model.use_dc_adjustment:
        theta[2] = -0.1
    f_val, grad = model._objective(theta, data)
    num = central_diff(lambda t: model._objective(t, data)[0], theta)
    np.testing.assert_allclose(grad, num, rtol=1e-5, atol=1e-4)


def test_parameter_recovery(league):
    matches, truth = league
    m = DixonColes().fit(matches)
    teams = truth["attack"].index
    assert m.converged_
    assert np.corrcoef(m.attack_[teams], truth["attack"])[0, 1] > 0.75
    assert np.corrcoef(m.defence_[teams], truth["defence"])[0, 1] > 0.75
    assert abs(m.home_adv_ - truth["home_adv"]) < 0.1
    assert -0.25 <= m.rho_ <= 0.05
    assert abs(m.attack_.sum()) < 1e-9 and abs(m.defence_.sum()) < 1e-9     # sum-to-zero


def test_recentring_does_not_change_predictions(league):
    matches, _ = league
    m = DixonColes().fit(matches)
    lam, mu = m.predict_rates("Team 01", "Team 02")
    m.attack_ += 0.3
    m.base_ -= 0.3                     # the invariant shift
    lam2, mu2 = m.predict_rates("Team 01", "Team 02")
    assert lam == pytest.approx(lam2) and mu == pytest.approx(mu2)


def test_estimate_rho_recovers_truth():
    rng = np.random.default_rng(1)
    n, true_rho = 20_000, -0.12
    lam = np.exp(rng.normal(0.35, 0.3, n))
    mu = np.exp(rng.normal(0.10, 0.3, n))
    x, y = np.empty(n, int), np.empty(n, int)
    for k in range(n):
        m = scoreline_matrix(lam[k], mu[k], true_rho, 10)
        x[k], y[k] = divmod(int(rng.choice(m.size, p=m.ravel())), m.shape[1])
    assert estimate_rho(lam, mu, x, y) == pytest.approx(true_rho, abs=0.035)


def test_no_lookahead(league):
    matches, _ = league
    cutoff = pd.Timestamp(matches[DATE].iloc[600])
    m = DixonColes().fit(matches, as_of=cutoff)
    assert m.n_matches_ == int((matches[DATE] < cutoff).sum())
    with pytest.raises(ValueError):
        time_decay_weights(matches[DATE], cutoff, 0.002)


def test_unknown_team_uses_prior(league):
    matches, _ = league
    m = DixonColes().fit(matches)
    lam_new, _ = m.predict_rates("Brand New FC", "Team 01")
    assert lam_new > 0


# ----------------------------------------------------------------- Elo
def test_elo_is_zero_sum_and_rewards_margin():
    df = pd.DataFrame({
        DATE: pd.to_datetime(["2025-08-01", "2025-08-01", "2025-08-08"]),
        HOME: ["A", "C", "B"], AWAY: ["B", "D", "C"], HG: [3, 1, 1], AG: [0, 0, 1],
    })
    elo = EloRatings(season_regression=0.0).fit(df)
    assert elo.ratings_.sum() == pytest.approx(4 * 1500.0)
    assert elo.ratings_["A"] - 1500 > elo.ratings_["C"] - 1500 > 0      # 3-0 moves more than 1-0
    assert elo.mov_multiplier(3, 0) > elo.mov_multiplier(2, 0) > elo.mov_multiplier(1, 0)
    assert elo.mov_multiplier(3, 300) < elo.mov_multiplier(3, -300)     # autocorrelation fix


# ----------------------------------------------------------------- value and staking
def test_expected_value_and_kelly():
    assert expected_value(0.5, 2.2) == pytest.approx(0.1)
    assert kelly_fraction(0.5, 2.2) == pytest.approx(0.1 / 1.2)
    assert kelly_fraction(0.4, 2.2) == 0.0
    b, p, push = 0.8, 0.45, 0.25                     # draw-no-bet style push
    q = 1 - p - push
    assert kelly_fraction(p, 1.8, p_push=push) == pytest.approx((b * p - q) / (b * (p + q)))
    f_star = kelly_fraction(0.55, 2.0)               # Kelly maximises expected log growth
    growth = lambda f: 0.55 * math.log(1 + f) + 0.45 * math.log(1 - f)
    assert growth(f_star) > growth(f_star + 0.01) and growth(f_star) > growth(f_star - 0.01)
    assert expected_value(0.5, 2.1, commission=0.05) < expected_value(0.5, 2.1)


@pytest.mark.parametrize("method", ["proportional", "power", "shin"])
def test_margin_removal(method):
    odds = [2.10, 3.40, 3.80]
    probs, overround = implied_probabilities(odds, method)
    assert probs.sum() == pytest.approx(1.0)
    assert overround == pytest.approx(sum(1 / o for o in odds) - 1)
    assert np.all((probs > 0) & (probs < 1))


def test_shin_gives_favourite_more_than_proportional():
    p_prop, _ = implied_probabilities([1.25, 6.0, 13.0], "proportional")
    p_shin, _ = implied_probabilities([1.25, 6.0, 13.0], "shin")
    assert p_shin[0] > p_prop[0] and p_shin[2] < p_prop[2]


# ----------------------------------------------------------------- facade and stacker
def test_predictor_end_to_end(league):
    matches, _ = league
    model = MatchPredictor().fit(matches)
    teams = model.teams(active_within_days=120)
    odds = {"home": 2.5, "draw": 3.4, "away": 2.9, "over_2.5": 1.9, "under_2.5": 1.95,
            "home & btts_yes": 6.5, "dnb_home": 1.75}
    p = model.predict(teams[0], teams[1], book_odds=odds)
    assert p.matrix_6x6.shape == (6, 6)
    assert sum(p.probabilities[k] for k in ("home", "draw", "away")) == pytest.approx(1.0)
    assert len(p.value_bets) == len(odds)
    json.dumps(p.to_dict())
    frame = model.predict_frame(pd.DataFrame({HOME: [teams[0]], AWAY: [teams[1]]}))
    assert frame["p_home"].iloc[0] == pytest.approx(p.probabilities["home"])


def test_stacker_learns_to_trust_the_less_noisy_signal():
    rng = np.random.default_rng(5)
    n = 4000
    s_h, s_a = rng.normal(0, 0.3, n), rng.normal(0, 0.3, n)
    log_lam, log_mu = 0.3 + s_h, 0.05 + s_a
    df = pd.DataFrame({
        "home_log_rate_goals": log_lam + rng.normal(0, 0.25, n),   # noisy
        "away_log_rate_goals": log_mu + rng.normal(0, 0.25, n),
        "home_log_rate_xg": log_lam + rng.normal(0, 0.08, n),      # sharper
        "away_log_rate_xg": log_mu + rng.normal(0, 0.08, n),
        HG: rng.poisson(np.exp(log_lam)), AG: rng.poisson(np.exp(log_mu)),
    })
    rows = GoalRateStacker.to_team_rows(df)
    st = GoalRateStacker().fit(rows)
    coef = st.coefficients()
    assert coef["log_rate_xg"] > coef["log_rate_goals"] > -0.05
    pred = st.predict_rate(rows)
    true = np.exp(np.concatenate([log_lam, log_mu]))
    assert np.corrcoef(pred, true)[0, 1] > 0.9
