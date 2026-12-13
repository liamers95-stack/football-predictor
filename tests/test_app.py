"""Features, backtest and API checks (run on the bundled sample data)."""
import numpy as np
import pandas as pd
import pytest

from engine.backtest import calibration_table, evaluate, outcome_index, score_1x2, score_binary, walk_forward
from engine.data_pipeline import load_league_data
from engine.features import add_rolling_features, fixture_features, team_log
from engine.model import ModelConfig


@pytest.fixture(scope="module")
def epl():
    return load_league_data("EPL", prefer="sample")


# ------------------------------------------------------------------ features
def test_rolling_features_use_only_past_matches(epl):
    m = epl.matches.sort_values("date").reset_index(drop=True)
    f = add_rolling_features(m)
    k = 900
    team = f.loc[k, "home_team"]
    prev = team_log(m.iloc[:k])
    prev = prev[prev["team"] == team].sort_values("date")
    assert f.loc[k, "home_roll5_npxg_diff"] == pytest.approx(prev["npxg_diff"].tail(5).mean())
    assert f.loc[k, "home_roll10_goals_diff"] == pytest.approx(prev["goals_diff"].tail(10).mean())


def test_fixture_features_match_training_definition(epl):
    m = epl.matches.sort_values("date").reset_index(drop=True)
    f = add_rolling_features(m)
    k = len(m) - 1
    row = m.iloc[k]
    ff = fixture_features(m, row["home_team"], row["away_team"], row["date"])
    assert ff["home_roll5_npxg_diff"] == pytest.approx(f.loc[k, "home_roll5_npxg_diff"])
    assert ff["away_rest_days"] == pytest.approx(f.loc[k, "away_rest_days"])


# ------------------------------------------------------------------ scoring rules
def test_scoring_rules_on_known_values():
    p = np.array([[1.0, 0.0, 0.0], [0.5, 0.3, 0.2]])
    y = np.array([0, 2])
    s = score_1x2(p, y)
    assert s["log_loss"] == pytest.approx((-np.log(1.0) - np.log(0.2)) / 2)
    assert s["brier"] == pytest.approx((0 + (0.25 + 0.09 + 0.64)) / 2)
    # RPS for the second row: cumulative (0.5, 0.8) v (0, 0) -> (0.25 + 0.64) / 2
    assert s["rps"] == pytest.approx((0 + 0.445) / 2)
    assert score_binary(np.array([0.5]), np.array([1]))["brier"] == pytest.approx(0.25)
    assert list(outcome_index([2, 1, 0], [1, 1, 3])) == [0, 1, 2]
    cal = calibration_table(np.full(50, 0.62), np.r_[np.ones(31), np.zeros(19)])
    assert cal[0]["observed"] == pytest.approx(0.62) and cal[0]["n"] == 50


def test_walk_forward_is_out_of_sample(epl):
    m = epl.matches
    start = pd.Timestamp("2026-10-01")
    oof = walk_forward(m, ModelConfig(), start=start, progress=False)
    assert len(oof) == int((m["date"] >= start).sum())
    assert (oof["refit_date"] <= oof["date"]).all()               # fitted before every predicted match
    assert (oof["date"] < oof["refit_date"] + pd.Timedelta(days=7)).all()
    np.testing.assert_allclose(oof[["p_home", "p_draw", "p_away"]].sum(axis=1), 1.0, atol=1e-9)
    res = evaluate(oof, naive_rates=[0.45, 0.25, 0.30])
    assert res["model"]["1x2"]["log_loss"] < res["naive"]["1x2"]["log_loss"] + 0.05
    assert "market" in res


# ------------------------------------------------------------------ API
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.app import app
    with TestClient(app) as c:
        yield c


def test_api_end_to_end(client):
    assert client.get("/health").json()["status"] == "ok"
    leagues = {lg["key"]: lg for lg in client.get("/leagues").json()}
    assert set(leagues) == {"EPL", "CHAMP", "SPL", "UCL"}
    fx = client.get("/leagues/EPL/fixtures").json()["fixtures"]
    assert fx and abs(fx[0]["p_home"] + fx[0]["p_draw"] + fx[0]["p_away"] - 1) < 1e-9
    body = {"league": "EPL", "home_team": fx[0]["home_team"], "away_team": fx[0]["away_team"],
            "book_odds": {"home": 2.4, "draw": 3.6, "away": 3.0, "home & btts_yes": 5.5}, "bankroll": 200}
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    d = r.json()
    grid = np.array(d["scoreline_matrix"]["probabilities"])
    assert grid.shape == (6, 6) and grid.sum() == pytest.approx(1.0, abs=1e-3)
    assert {b["selection"] for b in d["value_bets"]} == set(body["book_odds"])
    assert any(b["market_prob"] is not None for b in d["value_bets"])      # 1X2 de-vigged
    assert client.post("/predict", json={**body, "book_odds": {"bogus": 2.0}}).status_code == 422
    assert client.post("/predict", json={**body, "away_team": body["home_team"]}).status_code == 422
    team = fx[0]["home_team"]
    form = client.get(f"/leagues/EPL/form/{team}").json()
    assert form["has_xg"] and len(form["matches"]) > 10
    assert client.get("/leagues/UCL/teams").json()["teams"]
    assert client.get("/leagues/SPL/ratings").json()["ratings"][0]["rank"] == 1
    assert client.get("/leagues/XYZ/teams").status_code == 404
