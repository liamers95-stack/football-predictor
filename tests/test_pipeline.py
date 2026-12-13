"""Data-pipeline checks: parsers on real-format payloads, name matching, full offline builds."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from engine.data_pipeline import (
    LEAGUES, HttpClient, LeagueSpec, Pipeline, display_name, load_league_data, match_names,
    normalize_name, parse_clubelo, parse_fdco_csv, parse_fdorg_matches, parse_openfootball_cl_txt,
    parse_openfootball_json, parse_understat, season_code, season_label, understat_from_html,
    current_season_start,
)
from engine.model import AG, HG, HNPXG, HXG, MatchPredictor, ModelConfig
from tests.fake_sources import (DATA, FDCO_TEAMS, UNDERSTAT_NAMES, FakeClient, build_payloads,
                                fdco_csv, season_rows)


def test_season_helpers():
    assert season_code(2025) == "2526" and season_label(2025) == "2025-26"
    assert current_season_start(date(2026, 12, 13)) == 2026
    assert current_season_start(date(2027, 3, 1)) == 2026


def test_fdco_parser_reads_results_and_prefers_pinnacle_odds():
    rows = season_rows("E0", FDCO_TEAMS["E0_2025"], 2025, np.random.default_rng(1))
    df = parse_fdco_csv(fdco_csv(rows), 2025, league="E0", country="ENG")
    assert len(df) == 380 and df["date"].min() == pd.Timestamp("2025-08-16")
    assert df[["odds_home", "odds_close_home", "odds_over25"]].notna().all().all()
    assert (df["home_goals"] >= 0).all() and df["season"].iloc[0] == "2025-26"


def test_understat_parser_joins_npxg_from_team_histories():
    rows = season_rows("E0", FDCO_TEAMS["E0_2025"], 2025, np.random.default_rng(2), until="2025-10-01")
    from tests.fake_sources import understat_json
    us = parse_understat(json.loads(understat_json(rows, UNDERSTAT_NAMES)))
    played = us[us["is_result"]]
    assert len(us) == 380 and len(played) == int(rows["played"].sum())
    assert played[[HXG, HNPXG, "home_deep"]].notna().all().all()
    assert us.loc[~us["is_result"], HXG].isna().all()


def test_understat_legacy_html_fallback():
    payload = json.dumps([{"id": "1", "isResult": True, "h": {"title": "Arsenal"}, "a": {"title": "Chelsea"},
                           "goals": {"h": "2", "a": "1"}, "xG": {"h": "1.9", "a": "0.7"},
                           "datetime": "2025-08-16 15:00:00"}])
    escaped = "".join(f"\\x{ord(c):02x}" for c in payload)
    html = f"<script>var datesData = JSON.parse('{escaped}');</script>"
    data = understat_from_html(html)
    assert data["dates"][0]["h"]["title"] == "Arsenal"


def test_openfootball_cl_parser_uses_90_minute_scores():
    cl = parse_openfootball_cl_txt((DATA / "openfootball_cl_2025-26.txt").read_text(encoding="utf-8"))
    assert len(cl) == 189 and cl["is_result"].all()
    juve = cl[cl["home_team"].str.contains("Juventus") & cl["away_team"].str.contains("Galatasaray")].iloc[-1]
    assert (juve[HG], juve[AG]) == (3, 0)              # 3-2 a.e.t. but 3-0 after 90 minutes
    final = cl.iloc[-1]
    assert final["neutral"] == 1 and (final[HG], final[AG]) == (1, 1)


def test_openfootball_json_parser_handles_both_score_shapes():
    data = json.loads((DATA / "openfootball_en1_2026-27.json").read_text(encoding="utf-8"))
    df = parse_openfootball_json(data)
    assert len(df) == 380 and df["is_result"].sum() == 50


def test_fdorg_parser_uses_regular_time_after_extra_time():
    data = {"matches": [
        {"utcDate": "2026-05-30T16:00:00Z", "status": "FINISHED", "stage": "FINAL",
         "homeTeam": {"name": "Paris Saint-Germain FC"}, "awayTeam": {"name": "Arsenal FC"},
         "score": {"duration": "PENALTY_SHOOTOUT", "fullTime": {"home": 5, "away": 4},
                   "regularTime": {"home": 1, "away": 1}, "extraTime": {"home": 0, "away": 0},
                   "penalties": {"home": 4, "away": 3}}},
        {"utcDate": "2026-12-09T20:00:00Z", "status": "TIMED", "stage": "LEAGUE_STAGE",
         "homeTeam": {"name": "Arsenal FC"}, "awayTeam": {"name": "FC Bayern München"},
         "score": {"duration": "REGULAR", "fullTime": {"home": None, "away": None}}},
        {"utcDate": "2027-03-01T20:00:00Z", "status": "SCHEDULED", "stage": "LAST_16",
         "homeTeam": {"name": None}, "awayTeam": {"name": None}, "score": {}},
    ]}
    df = parse_fdorg_matches(data)
    assert len(df) == 2
    assert (df.iloc[0][HG], df.iloc[0][AG], df.iloc[0]["neutral"]) == (1, 1, 1)
    assert not df.iloc[1]["is_result"]


def test_clubelo_parser():
    df = parse_clubelo("Rank,Club,Country,Level,Elo,From,To\n1,Liverpool,ENG,1,2001.5,2025-07-01,2025-07-10\n"
                       "None,Forest,ENG,1,1700,2025-07-01,2025-07-10\n")
    assert list(df["club"]) == ["Liverpool", "Forest"] and df["elo"].iloc[0] == pytest.approx(2001.5)


# ------------------------------------------------------------------ name matching
def test_understat_and_openfootball_names_map_onto_football_data_names():
    fd = FDCO_TEAMS["E0_2025"]
    us = [UNDERSTAT_NAMES.get(t, t) for t in fd]
    m = match_names(us, fd)
    assert all(m[UNDERSTAT_NAMES.get(t, t)] == t for t in fd)
    data = json.loads((DATA / "openfootball_en1_2026-27.json").read_text(encoding="utf-8"))
    of = sorted({x["team1"] for x in data["matches"]})
    m2 = match_names(of, FDCO_TEAMS["E0_2026"])
    assert m2["Nottingham Forest FC"] == "Nott'm Forest" and m2["Manchester United FC"] == "Man United"
    assert m2["Hull City AFC"] == "Hull" and m2["Brighton & Hove Albion FC"] == "Brighton"
    assert None not in m2.values()


@pytest.mark.parametrize("ucl,country_div,expected", [
    ("Paris Saint-Germain FC", "F1", "Paris SG"), ("AS Monaco FC", "F1", "Monaco"),
    ("Olympique de Marseille", "F1", "Marseille"), ("Club Atlético de Madrid", "SP1", "Ath Madrid"),
    ("Athletic Club", "SP1", "Ath Bilbao"), ("Real Madrid CF", "SP1", "Real Madrid"),
    ("FC Bayern München", "D1", "Bayern Munich"), ("Bayer 04 Leverkusen", "D1", "Leverkusen"),
    ("Eintracht Frankfurt", "D1", "Ein Frankfurt"), ("Borussia Dortmund", "D1", "Dortmund"),
    ("FC Internazionale Milano", "I1", "Inter"), ("SSC Napoli", "I1", "Napoli"),
    ("Sport Lisboa e Benfica", "P1", "Benfica"), ("Sporting Clube de Portugal", "P1", "Sp Lisbon"),
    ("Royale Union Saint-Gilloise", "B1", "St. Gilloise"), ("Club Brugge KV", "B1", "Club Brugge"),
    ("PAE Olympiakos SFP", "G1", "Olympiakos"), ("PSV", "N1", "PSV Eindhoven"), ("AFC Ajax", "N1", "Ajax"),
    ("Galatasaray SK", "T1", "Galatasaray"), ("Newcastle United FC", "E0_2025", "Newcastle"),
])
def test_european_names_map_onto_domestic_names(ucl, country_div, expected):
    assert match_names([ucl], FDCO_TEAMS[country_div])[ucl] == expected


def test_normalisation_and_display_names():
    assert normalize_name("Nott'm Forest") == normalize_name("Nottingham Forest FC")
    assert display_name("FK Bodø/Glimt") == "Bodø/Glimt" and display_name("SK Slavia Praha") == "Slavia Praha"


# ------------------------------------------------------------------ full builds (offline)
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    client = FakeClient(build_payloads())
    pipe = Pipeline(client, seasons=[2025, 2026], api_key="", today=date(2026, 12, 13), out_dir=out)
    reports = pipe.run(["EPL", "UCL"])
    return out, reports, client


def test_epl_build_merges_xg_and_fixtures(built):
    out, reports, _ = built
    m = pd.read_csv(out / "EPL_matches.csv", parse_dates=["date"])
    meta = json.loads((out / "EPL_meta.json").read_text())
    assert reports["EPL"].mode == "live" and len(m) > 500
    assert meta["xg_coverage"] > 0.99, meta["warnings"]
    fx = pd.read_csv(out / "EPL_fixtures.csv")
    assert len(fx) > 50 and fx["date"].min() >= "2026-12-13"
    from tests.fake_sources import FIXTURE_PAIR
    nxt = fx[(fx["home_team"] == FIXTURE_PAIR[0]) & (fx["away_team"] == FIXTURE_PAIR[1])]
    assert len(nxt) == 1 and nxt["odds_home"].iloc[0] == 6.5         # odds taken from fixtures.csv
    assert nxt["source"].iloc[0] == "football-data.co.uk"
    seeds = pd.read_csv(out / "EPL_elo_seed.csv")
    assert {"Nott'm Forest", "Man City"} <= set(seeds["team"])


def test_ucl_build_links_leagues_and_maps_names(built):
    out, reports, _ = built
    m = pd.read_csv(out / "UCL_matches.csv", parse_dates=["date"])
    meta = json.loads((out / "UCL_meta.json").read_text())
    cont = m[m["competition"] == "continental"]
    assert len(cont) == 189
    teams = set(cont["home_team"]) | set(cont["away_team"])
    for name in ("Arsenal", "Paris SG", "Bayern Munich", "Inter", "Ath Madrid", "Benfica", "Slavia Praha", "Bodø/Glimt"):
        assert name in teams, name
    assert meta["unmatched"] == [], meta["unmatched"]
    assert m[HXG].notna().all() and 0 < m["xg_real"].mean() < 1          # hybrid xG
    assert m[HNPXG].isna().all()


def test_cross_league_model_fits_on_built_ucl_data(built):
    out, _, _ = built
    m = pd.read_csv(out / "UCL_matches.csv", parse_dates=["date"])
    seeds = pd.read_csv(out / "UCL_elo_seed.csv")
    model = MatchPredictor(ModelConfig(elo_prior=True, competition_weights={"league": 1.0, "continental": 1.2}))
    model.fit(m, initial_elo=dict(zip(seeds["team"], seeds["elo"])))
    p = model.predict("Arsenal", "Bayern Munich", neutral=False)
    assert sum(p.probabilities[k] for k in ("home", "draw", "away")) == pytest.approx(1.0)
    assert model.xg_source_ == "xg" and hasattr(model, "elo_prior_beta_")
    p2 = model.predict("Kairat", "Real Madrid")        # Europe-only club: falls back on its priors
    assert p2.probabilities["away"] > p2.probabilities["home"] or p2.exp_goals_away > 0


def test_http_client_caches_and_respects_offline(tmp_path):
    c = HttpClient(cache_dir=tmp_path, offline=True)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "a.csv").write_text("hello", encoding="utf-8")
    assert c.get_text("https://example.com/a.csv", "x/a.csv") == "hello"
    assert c.get_text("https://example.com/b.csv", "x/b.csv") is None
    assert c.stats["cache"] == 1


def test_sample_data_loads_for_every_league():
    for key in LEAGUES:
        d = load_league_data(key, prefer="sample")
        assert d.mode == "sample" and len(d.matches) > 100 and len(d.fixtures) > 0
