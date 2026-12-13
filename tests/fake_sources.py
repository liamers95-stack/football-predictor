"""Payloads in the exact formats of each live source, so the pipeline can be tested offline.

Team names follow each source's real naming style (football-data.co.uk short names,
Understat long names, ClubElo compact names). Results are random.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from engine.data_pipeline import HttpClient

DATA = Path(__file__).parent / "data"

FDCO_HEADER = ["Div", "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HTHG", "HTAG", "HTR",
               "Referee", "HS", "AS", "HST", "AST", "B365H", "B365D", "B365A", "PSH", "PSD", "PSA", "MaxH",
               "MaxD", "MaxA", "AvgH", "AvgD", "AvgA", "B365>2.5", "B365<2.5", "P>2.5", "P<2.5", "Max>2.5",
               "Max<2.5", "Avg>2.5", "Avg<2.5", "AHh", "B365CH", "B365CD", "B365CA", "PSCH", "PSCD", "PSCA",
               "AvgCH", "AvgCD", "AvgCA", "PC>2.5", "PC<2.5", "AvgC>2.5", "AvgC<2.5", "BFECAHA"]

FDCO_TEAMS: Dict[str, List[str]] = {
    "E0_2025": ["Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Burnley", "Chelsea",
                "Crystal Palace", "Everton", "Fulham", "Leeds", "Liverpool", "Man City", "Man United",
                "Newcastle", "Nott'm Forest", "Sunderland", "Tottenham", "West Ham", "Wolves"],
    "E0_2026": ["Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton", "Chelsea", "Coventry",
                "Crystal Palace", "Everton", "Fulham", "Hull", "Ipswich", "Leeds", "Liverpool", "Man City",
                "Man United", "Newcastle", "Nott'm Forest", "Sunderland", "Tottenham"],
    "SP1": ["Alaves", "Ath Bilbao", "Ath Madrid", "Barcelona", "Betis", "Celta", "Elche", "Espanol", "Getafe",
            "Girona", "Levante", "Mallorca", "Osasuna", "Oviedo", "Real Madrid", "Sevilla", "Sociedad",
            "Valencia", "Vallecano", "Villarreal"],
    "D1": ["Augsburg", "Bayern Munich", "Dortmund", "Ein Frankfurt", "FC Koln", "Freiburg", "Hamburg",
           "Heidenheim", "Hoffenheim", "Leverkusen", "M'gladbach", "Mainz", "RB Leipzig", "St Pauli",
           "Stuttgart", "Union Berlin", "Werder Bremen", "Wolfsburg"],
    "I1": ["Atalanta", "Bologna", "Cagliari", "Como", "Cremonese", "Fiorentina", "Genoa", "Inter", "Juventus",
           "Lazio", "Lecce", "Milan", "Napoli", "Parma", "Pisa", "Roma", "Sassuolo", "Torino", "Udinese", "Verona"],
    "F1": ["Angers", "Auxerre", "Brest", "Le Havre", "Lens", "Lille", "Lorient", "Lyon", "Marseille", "Metz",
           "Monaco", "Nantes", "Nice", "Paris FC", "Paris SG", "Rennes", "Strasbourg", "Toulouse"],
    "N1": ["Ajax", "AZ Alkmaar", "Excelsior", "Feyenoord", "For Sittard", "Go Ahead Eagles", "Groningen",
           "Heerenveen", "Heracles", "NAC Breda", "Nijmegen", "PSV Eindhoven", "Sparta Rotterdam", "Telstar",
           "Twente", "Utrecht", "Volendam", "Zwolle"],
    "P1": ["Alverca", "Arouca", "AVS", "Benfica", "Braga", "Casa Pia", "Estoril", "Estrela", "Famalicao",
           "Gil Vicente", "Guimaraes", "Moreirense", "Nacional", "Porto", "Rio Ave", "Santa Clara",
           "Sp Lisbon", "Tondela"],
    "B1": ["Anderlecht", "Antwerp", "Cercle Brugge", "Charleroi", "Club Brugge", "Dender", "Genk", "Gent",
           "Mechelen", "Oud-Heverlee Leuven", "RAAL La Louviere", "St Truiden", "St. Gilloise", "Standard",
           "Waregem", "Westerlo"],
    "T1": ["Alanyaspor", "Antalyaspor", "Besiktas", "Eyupspor", "Fenerbahce", "Galatasaray", "Gaziantep",
           "Genclerbirligi", "Goztep", "Karagumruk", "Kasimpasa", "Kayserispor", "Kocaelispor", "Konyaspor",
           "Rizespor", "Samsunspor", "Trabzonspor", "Buyuksehyr"],
    "G1": ["AEK", "Aris", "Asteras Tripolis", "Atromitos", "Kifisia", "Larisa", "Levadiakos", "OFI Crete",
           "Olympiakos", "Panathinaikos", "Panetolikos", "PAOK", "Panserraikos", "Volos NFC"],
    "SC0": ["Aberdeen", "Celtic", "Dundee", "Dundee United", "Falkirk", "Hearts", "Hibernian", "Kilmarnock",
            "Livingston", "Motherwell", "Rangers", "St Mirren"],
}
UNDERSTAT_NAMES = {"Man City": "Manchester City", "Man United": "Manchester United", "Newcastle": "Newcastle United",
                   "Nott'm Forest": "Nottingham Forest", "Wolves": "Wolverhampton Wanderers"}
FIXTURE_PAIR: List[str] = []
CLUBELO_ENG = {"Man City": "Man City", "Man United": "Man United", "Nott'm Forest": "Forest", "Wolves": "Wolves",
               "Newcastle": "Newcastle"}


def _rr(teams: List[str], rng) -> List[tuple]:
    t = list(teams)
    n = len(t)
    out = []
    for r in range(n - 1):
        out.append([(t[i], t[n - 1 - i]) if (r + i) % 2 == 0 else (t[n - 1 - i], t[i]) for i in range(n // 2)])
        t = [t[0], t[-1]] + t[1:-1]
    return out + [[(a, h) for h, a in rnd] for rnd in out]


def season_rows(div: str, teams: List[str], season: int, rng, until: Optional[str] = None) -> pd.DataFrame:
    rows = []
    start = pd.Timestamp(f"{season}-08-16")
    for r, rnd in enumerate(_rr(teams, rng)):
        when = start + pd.Timedelta(days=7 * r)
        for h, a in rnd:
            lam, mu = np.exp(rng.normal(0.35, 0.3)), np.exp(rng.normal(0.1, 0.3))
            rows.append({"date": when, "div": div, "home": h, "away": a, "hg": rng.poisson(lam), "ag": rng.poisson(mu),
                         "lam": lam, "mu": mu, "played": until is None or when < pd.Timestamp(until)})
    return pd.DataFrame(rows)


def fdco_csv(rows: pd.DataFrame) -> str:
    out = []
    for r in rows[rows["played"]].itertuples():
        odds = [round(float(x), 2) for x in np.random.default_rng(len(out)).uniform(1.5, 6.0, 3)]
        ou = [1.9, 1.95]
        vals = {"Div": r.div, "Date": r.date.strftime("%d/%m/%Y"), "Time": "15:00", "HomeTeam": r.home,
                "AwayTeam": r.away, "FTHG": r.hg, "FTAG": r.ag, "FTR": "H" if r.hg > r.ag else ("D" if r.hg == r.ag else "A"),
                "B365H": odds[0], "B365D": odds[1], "B365A": odds[2], "PSH": odds[0], "PSD": odds[1], "PSA": odds[2],
                "AvgH": odds[0], "AvgD": odds[1], "AvgA": odds[2], "MaxH": odds[0] + 0.1, "MaxD": odds[1] + 0.1,
                "MaxA": odds[2] + 0.1, "P>2.5": ou[0], "P<2.5": ou[1], "Avg>2.5": ou[0], "Avg<2.5": ou[1],
                "PSCH": odds[0], "PSCD": odds[1], "PSCA": odds[2], "PC>2.5": ou[0], "PC<2.5": ou[1]}
        out.append(",".join(str(vals.get(c, "")) for c in FDCO_HEADER))
    return ",".join(FDCO_HEADER) + "\n" + "\n".join(out) + "\n"


def understat_json(rows: pd.DataFrame, rename: Mapping[str, str]) -> str:
    dates, hist = [], {}
    for k, r in enumerate(rows.itertuples()):
        h, a = rename.get(r.home, r.home), rename.get(r.away, r.away)
        dt = (r.date + pd.Timedelta(hours=19)).strftime("%Y-%m-%d %H:%M:%S")
        played = bool(r.played)
        hx, ax = round(r.lam, 2), round(r.mu, 2)
        dates.append({"id": str(k), "isResult": played, "h": {"id": h, "title": h, "short_title": h[:3]},
                      "a": {"id": a, "title": a, "short_title": a[:3]},
                      "goals": {"h": str(r.hg) if played else None, "a": str(r.ag) if played else None},
                      "xG": {"h": str(hx) if played else None, "a": str(ax) if played else None},
                      "datetime": dt, "forecast": {"w": "0.4", "d": "0.3", "l": "0.3"}})
        if played:
            for team, xg, xga, side in ((h, hx, ax, "h"), (a, ax, hx, "a")):
                hist.setdefault(team, []).append({"h_a": side, "xG": xg, "xGA": xga, "npxG": round(xg * 0.92, 2),
                                                  "npxGA": round(xga * 0.92, 2), "deep": 5, "deep_allowed": 4,
                                                  "date": dt, "scored": 1, "missed": 1})
    teams = {t: {"id": t, "title": t, "history": v} for t, v in hist.items()}
    return json.dumps({"dates": dates, "teams": teams, "players": []})


def clubelo_csv(entries: List[tuple]) -> str:
    lines = ["Rank,Club,Country,Level,Elo,From,To"]
    for i, (club, country, elo) in enumerate(entries, start=1):
        lines.append(f"{i},{club},{country},1,{elo},2025-07-01,2025-07-20")
    return "\n".join(lines) + "\n"


class FakeClient(HttpClient):
    """Serves canned payloads by URL substring; records requested URLs."""

    def __init__(self, payloads: Mapping[str, str]):
        super().__init__(offline=True)
        self.payloads = dict(payloads)
        self.requested: List[str] = []

    def get_text(self, url, cache_key, headers=None, immutable=False, max_age_hours=None, validate=None):
        self.requested.append(url)
        for key, text in self.payloads.items():
            if key in url:
                return text if (validate is None or validate(text)) else None
        return None


def build_payloads(seed: int = 0) -> Dict[str, str]:
    rng = np.random.default_rng(seed)
    p: Dict[str, str] = {}
    e25 = season_rows("E0", FDCO_TEAMS["E0_2025"], 2025, rng)
    e26 = season_rows("E0", FDCO_TEAMS["E0_2026"], 2026, rng, until="2026-12-08")
    p["mmz4281/2526/E0.csv"] = fdco_csv(e25)
    p["mmz4281/2627/E0.csv"] = fdco_csv(e26)
    p["getLeagueData/EPL/2025"] = understat_json(e25, UNDERSTAT_NAMES)
    p["getLeagueData/EPL/2026"] = understat_json(e26, UNDERSTAT_NAMES)
    for div in ("SP1", "D1", "I1", "F1", "N1", "P1", "B1", "T1", "G1", "SC0"):
        for season, code in ((2025, "2526"), (2026, "2627")):
            p[f"mmz4281/{code}/{div}.csv"] = fdco_csv(season_rows(div, FDCO_TEAMS[div], season, rng,
                                                                  until="2026-12-08" if season == 2026 else None))
    p["2025-26/cl.txt"] = (DATA / "openfootball_cl_2025-26.txt").read_text(encoding="utf-8")
    p["2026-27/en.1.json"] = (DATA / "openfootball_en1_2026-27.json").read_text(encoding="utf-8")
    eng = [(CLUBELO_ENG.get(t, t), "ENG", 1600 + 10 * i) for i, t in enumerate(FDCO_TEAMS["E0_2026"] + ["Burnley", "West Ham", "Wolves"])]
    esp = [("Real Madrid", "ESP", 1950), ("Barcelona", "ESP", 1960), ("Atletico", "ESP", 1880), ("Bilbao", "ESP", 1800)]
    p["api.clubelo.com/2025-07-15"] = clubelo_csv(eng + esp)
    p["api.clubelo.com/2026-07-15"] = clubelo_csv(eng + esp)
    # football-data.co.uk fixtures.csv carries odds for the next round: use a pairing not yet played.
    nxt = e26[~e26["played"]].iloc[0]
    FIXTURE_PAIR[:] = [nxt["home"], nxt["away"]]
    row = {c: "" for c in FDCO_HEADER}
    row.update({"Div": "E0", "Date": nxt["date"].strftime("%d/%m/%Y"), "Time": "15:00", "HomeTeam": nxt["home"],
                "AwayTeam": nxt["away"], "PSH": "6.5", "PSD": "4.6", "PSA": "1.5", "P>2.5": "1.8", "P<2.5": "2.05"})
    p["fixtures.csv"] = ",".join(FDCO_HEADER) + "\n" + ",".join(row[c] for c in FDCO_HEADER) + "\n"
    return p
