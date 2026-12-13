"""
engine/data_pipeline.py
=======================

Fetches, caches and normalises match data for the prediction engine.

Default leagues
---------------
EPL    English Premier League   results + odds   football-data.co.uk (E0)
                                xG, npxG, deep   Understat (EPL)
                                fixtures         Understat, openfootball, football-data.org*
CHAMP  English Championship     results + odds   football-data.co.uk (E1)    goals only
                                fixtures         openfootball, football-data.org*
SPL    Scottish Premiership     results + odds   football-data.co.uk (SC0)   goals only
UCL    Champions League         UCL results      football-data.org* (else openfootball, past seasons)
                                feeder leagues   football-data.co.uk (11 domestic leagues)
                                xG               Understat for big-five sides, goals elsewhere
                                Elo seeds        ClubElo
* optional, needs a free football-data.org key in .env (FOOTBALL_DATA_API_KEY).
ClubElo seeds the Elo ratings of every league so they start on one cross-league scale.

Rate limits and caching
-----------------------
Every request goes through one HttpClient: a minimum gap per host (football-data.org
6.5 s = under its 10 calls/minute free limit, Understat 3 s, others 1.5 s), retries
with exponential backoff on 429/5xx that honour Retry-After and football-data.org's
quota headers, and a disk cache in data/raw/. Completed seasons are cached for good;
current-season files refresh after --max-age-hours (default 6). If a source is down
the last cached copy is used, and if there is none the league falls back to the
bundled synthetic sample so the app still runs.

Usage
-----
python -m engine.data_pipeline update                # all leagues, last 4 seasons
python -m engine.data_pipeline update --leagues EPL SPL --seasons 3
python -m engine.data_pipeline update --force        # ignore cache freshness
python -m engine.data_pipeline status
python -m engine.data_pipeline sample                # rebuild synthetic sample data
"""
from __future__ import annotations

import argparse
import codecs
import io
import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from engine.model import (AG, ANPXG, AWAY, AXG, COMPETITION, DATE, HG, HNPXG, HOME, HXG, NEUTRAL,
                          SEASON, _simulate_xg, scoreline_matrix)

try:
    import requests
except ImportError:            # pragma: no cover - requests is in requirements.txt
    requests = None

try:
    from dotenv import load_dotenv
except ImportError:            # pragma: no cover
    load_dotenv = None

log = logging.getLogger("engine.data_pipeline")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
ALIAS_FILE = DATA_DIR / "team_aliases.csv"

if load_dotenv is not None:
    load_dotenv(ROOT / ".env")

FDCO_SEASON_URL = "https://www.football-data.co.uk/mmz4281/{code}/{div}.csv"
FDCO_FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
UNDERSTAT_API_URL = "https://understat.com/getLeagueData/{league}/{season}"
UNDERSTAT_PAGE_URL = "https://understat.com/league/{league}/{season}"
FDORG_MATCHES_URL = "https://api.football-data.org/v4/competitions/{code}/matches?season={season}"
FDORG_TEAMS_URL = "https://api.football-data.org/v4/competitions/{code}/teams?season={season}"
OPENFOOTBALL_JSON_URL = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/{stem}.json"
OPENFOOTBALL_CL_URL = "https://raw.githubusercontent.com/openfootball/champions-league/master/{season}/cl.txt"
CLUBELO_URL = "https://api.clubelo.com/{day}"

HOST_MIN_INTERVAL: Dict[str, float] = {
    "www.football-data.co.uk": 1.5,
    "understat.com": 3.0,
    "api.football-data.org": 6.5,          # free tier: 10 calls per minute
    "api.clubelo.com": 1.5,
    "raw.githubusercontent.com": 0.5,
}

ODDS_COLUMNS = ["odds_home", "odds_draw", "odds_away", "odds_close_home", "odds_close_draw",
                "odds_close_away", "max_home", "max_draw", "max_away", "odds_over25", "odds_under25",
                "odds_close_over25", "odds_close_under25"]
MATCH_COLUMNS = [DATE, "time", SEASON, "league", COMPETITION, "stage", HOME, AWAY, HG, AG,
                 HXG, AXG, HNPXG, ANPXG, "home_deep", "away_deep", "xg_real", NEUTRAL,
                 "home_country", "away_country", *ODDS_COLUMNS, "source"]
FIXTURE_COLUMNS = [DATE, "time", "league", "stage", HOME, AWAY, NEUTRAL, "odds_home", "odds_draw",
                   "odds_away", "odds_over25", "odds_under25", "source"]


# ======================================================================================
# League registry
# ======================================================================================

@dataclass(frozen=True)
class LeagueSpec:
    key: str
    name: str
    country: str
    fd_code: Optional[str] = None              # football-data.co.uk division
    understat: Optional[str] = None            # Understat league slug
    fdorg_code: Optional[str] = None           # football-data.org competition code
    openfootball: Optional[str] = None         # football.json file stem
    cross_league: bool = False
    feeders: Tuple[str, ...] = ()              # domestic divisions feeding a European competition


# football-data.co.uk division -> (country code, Understat slug or None)
DOMESTIC: Dict[str, Tuple[str, Optional[str]]] = {
    "E0": ("ENG", "EPL"), "E1": ("ENG", None), "SC0": ("SCO", None),
    "SP1": ("ESP", "La_liga"), "D1": ("GER", "Bundesliga"), "I1": ("ITA", "Serie_A"),
    "F1": ("FRA", "Ligue_1"), "N1": ("NED", None), "P1": ("POR", None), "B1": ("BEL", None),
    "T1": ("TUR", None), "G1": ("GRE", None),
}

LEAGUES: Dict[str, LeagueSpec] = {
    "EPL": LeagueSpec("EPL", "English Premier League", "ENG", fd_code="E0", understat="EPL",
                      fdorg_code="PL", openfootball="en.1"),
    "CHAMP": LeagueSpec("CHAMP", "English Championship", "ENG", fd_code="E1", fdorg_code="ELC",
                        openfootball="en.2"),
    "SPL": LeagueSpec("SPL", "Scottish Premiership", "SCO", fd_code="SC0", openfootball="sco.1"),
    "UCL": LeagueSpec("UCL", "UEFA Champions League", "EUR", fdorg_code="CL", cross_league=True,
                      feeders=("E0", "SP1", "D1", "I1", "F1", "N1", "P1", "B1", "T1", "G1", "SC0")),
}

# Country names (football-data.org areas) and odd codes -> the 3-letter codes used here and by ClubElo.
AREA_TO_CODE: Dict[str, str] = {
    "England": "ENG", "Spain": "ESP", "Germany": "GER", "Italy": "ITA", "France": "FRA",
    "Netherlands": "NED", "Portugal": "POR", "Belgium": "BEL", "Turkey": "TUR", "Türkiye": "TUR",
    "Greece": "GRE", "Scotland": "SCO", "Monaco": "FRA", "Austria": "AUT", "Switzerland": "SUI",
    "Denmark": "DEN", "Norway": "NOR", "Sweden": "SWE", "Czech Republic": "CZE", "Czechia": "CZE",
    "Croatia": "CRO", "Serbia": "SRB", "Ukraine": "UKR", "Azerbaijan": "AZE", "Kazakhstan": "KAZ",
    "Cyprus": "CYP", "Hungary": "HUN", "Poland": "POL", "Slovakia": "SVK", "Slovenia": "SVN",
    "Israel": "ISR", "Romania": "ROU", "Bulgaria": "BUL", "Russia": "RUS",
    "MCO": "FRA", "DEU": "GER", "NLD": "NED", "PRT": "POR", "GRC": "GRE", "CHE": "SUI", "DNK": "DEN",
}


# ======================================================================================
# Seasons
# ======================================================================================

def current_season_start(today: Optional[date] = None) -> int:
    """Season start year: July onwards belongs to the new season."""
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def season_code(start: int) -> str:
    """2025 -> '2526' (football-data.co.uk folder)."""
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def season_label(start: int) -> str:
    """2025 -> '2025-26'."""
    return f"{start}-{(start + 1) % 100:02d}"


def default_seasons(n: int = 4, today: Optional[date] = None) -> List[int]:
    cur = current_season_start(today)
    return list(range(cur - n + 1, cur + 1))


# ======================================================================================
# HTTP client: rate limiting, retries, disk cache
# ======================================================================================

def _decode(content: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


class HttpClient:
    """requests wrapper with per-host spacing, retry/backoff and a disk cache.

    get_text(url, cache_key, immutable=...) returns the cached copy when it is fresh
    (immutable files never expire), otherwise fetches. On failure it falls back to
    any stale cached copy, then to None. Nothing that fails `validate` is cached.
    """

    def __init__(self, cache_dir: Path = RAW_DIR, offline: bool = False, max_age_hours: float = 6.0,
                 retries: int = 3, timeout: float = 30.0, user_agent: Optional[str] = None,
                 min_interval: Optional[Mapping[str, float]] = None, force: bool = False):
        self.cache_dir = Path(cache_dir)
        self.offline = offline or os.getenv("FOOTBALL_OFFLINE", "0") == "1"
        self.max_age_hours = float(max_age_hours)
        self.retries = int(retries)
        self.timeout = float(timeout)
        self.force = force
        self.min_interval = {**HOST_MIN_INTERVAL, **dict(min_interval or {})}
        self._last: Dict[str, float] = {}
        self._dead: set = set()                    # hosts that failed to connect this run
        self._lock = threading.Lock()
        self.stats = {"network": 0, "cache": 0, "stale": 0, "failed": 0}
        self.session = None
        if requests is not None and not self.offline:
            self.session = requests.Session()
            self.session.headers["User-Agent"] = (user_agent or os.getenv("USER_AGENT")
                                                  or "football-predictor/0.3 (personal research)")

    def _throttle(self, host: str) -> None:
        gap = self.min_interval.get(host, 1.0)
        with self._lock:
            wait = self._last.get(host, -1e9) + gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.monotonic()

    @staticmethod
    def _quota_pause(resp) -> None:
        """football-data.org reports remaining calls; sleep out the minute if exhausted."""
        left = resp.headers.get("X-Requests-Available-Minute")
        reset = resp.headers.get("X-RequestCounter-Reset")
        if left is not None and left.strip() == "0" and reset:
            try:
                pause = min(float(reset) + 1.0, 65.0)
            except ValueError:
                pause = 60.0
            log.info("football-data.org quota used up: pausing %.0fs", pause)
            time.sleep(pause)

    @staticmethod
    def _retry_after(resp) -> Optional[float]:
        value = resp.headers.get("Retry-After")
        try:
            return float(value) if value else None
        except ValueError:
            return None

    def _write(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def get_text(self, url: str, cache_key: str, headers: Optional[Mapping[str, str]] = None,
                 immutable: bool = False, max_age_hours: Optional[float] = None,
                 validate: Optional[Callable[[str], bool]] = None) -> Optional[str]:
        path = self.cache_dir / cache_key
        fresh_for = self.max_age_hours if max_age_hours is None else max_age_hours
        if path.exists():
            age_h = (time.time() - path.stat().st_mtime) / 3600.0
            if self.offline or (not self.force and (immutable or age_h < fresh_for)):
                self.stats["cache"] += 1
                return path.read_text(encoding="utf-8")
        if self.offline or self.session is None:
            return None

        host = urlparse(url).netloc
        if host in self._dead:
            return path.read_text(encoding="utf-8") if path.exists() else None
        delay = 2.0
        connect_failures = 0
        for attempt in range(self.retries + 1):
            self._throttle(host)
            try:
                resp = self.session.get(url, headers=dict(headers or {}), timeout=self.timeout)
            except requests.RequestException as exc:
                log.warning("%s: %s (attempt %d/%d)", host, str(exc)[:120], attempt + 1, self.retries + 1)
                if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
                    connect_failures += 1
                if attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                continue
            self._quota_pause(resp)
            if resp.status_code == 200:
                text = _decode(resp.content)
                if validate is None or validate(text):
                    self._write(path, text)
                    self.stats["network"] += 1
                    return text
                log.warning("%s returned unexpected content for %s", host, url)
                break
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                wait = min(self._retry_after(resp) or delay, 120.0)
                log.warning("%s returned %d: retrying in %.0fs", host, resp.status_code, wait)
                time.sleep(wait)
                delay *= 2
                continue
            log.info("%s returned %d for %s", host, resp.status_code, url)
            break

        if connect_failures > self.retries:
            self._dead.add(host)
            log.warning("%s is not reachable: skipping it for the rest of this update", host)
        if path.exists():
            self.stats["stale"] += 1
            log.warning("Using stale cached copy of %s", url)
            return path.read_text(encoding="utf-8")
        self.stats["failed"] += 1
        return None


# ======================================================================================
# Team-name harmonisation
# ======================================================================================

_TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "Ae", "ß": "ss", "ł": "l", "Ł": "L",
                           "đ": "d", "Đ": "D", "ı": "i", "ð": "d", "þ": "th", "œ": "oe", "Œ": "Oe"})
_STOP_TOKENS = {"fc", "afc", "cf", "ac", "as", "sc", "sk", "fk", "kv", "bk", "if", "ff", "sfp",
                "pae", "ssc", "bc", "rc", "rcd", "cd", "ud", "sd", "ca", "club", "de", "da", "do",
                "del", "la", "le", "of", "the", "calcio", "clube", "futbol", "football", "and",
                "hotspur", "albion", "hove", "sv", "vfb", "vfl", "tsg", "ogc", "losc", "cp", "1899",
                "1909", "1846", "04", "05", "07", "1900", "1907", "1910", "1913"}
_TOKEN_MAP = {"man": "manchester", "utd": "united", "nottm": "nottingham", "sp": "sporting",
              "ein": "eintracht", "st": "saint", "wolves": "wolverhampton", "spurs": "tottenham",
              "brom": "bromwich", "sheff": "sheffield", "weds": "wednesday", "internazionale": "inter",
              "olympiacos": "olympiakos", "munich": "munchen", "psg": "paris saint germain"}
_PHRASE_MAP = {
    "athletic club": "athletic bilbao", "ath bilbao": "athletic bilbao",
    "ath madrid": "atletico madrid", "atletico de madrid": "atletico madrid",
    "club atletico de madrid": "atletico madrid", "atleti": "atletico madrid", "atletico": "atletico madrid",
    "paris sg": "paris saint germain", "paris saint germain fc": "paris saint germain",
    "sport lisboa e benfica": "benfica", "sl benfica": "benfica",
    "sp lisbon": "sporting", "sporting clube de portugal": "sporting", "sporting lisbon": "sporting",
    "rasenballsport leipzig": "rb leipzig", "mgladbach": "monchengladbach",
    "borussia monchengladbach": "monchengladbach", "bayer 04 leverkusen": "leverkusen",
    "bayer leverkusen": "leverkusen", "ein frankfurt": "eintracht frankfurt",
    "royale union saint gilloise": "union saint gilloise", "st gilloise": "union saint gilloise",
    "union sg": "union saint gilloise", "club brugge kv": "club brugge", "brugge": "club brugge",
    "inter milan": "inter", "fc internazionale milano": "inter", "ac milan": "milan",
    "pae olympiakos sfp": "olympiakos", "olympiakos piraeus": "olympiakos",
}


def normalize_name(name: str) -> str:
    """Lower-case, accent-free, punctuation-free, club-suffix-free form for matching."""
    s = unicodedata.normalize("NFKD", str(name).translate(_TRANSLIT))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = s.replace("&", " and ").replace("'", "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = _PHRASE_MAP.get(s, s)
    tokens: List[str] = []
    for tok in s.split():
        tokens.extend(_TOKEN_MAP.get(tok, tok).split())
    tokens = [t for t in tokens if t not in _STOP_TOKENS]
    s = " ".join(tokens)
    return _PHRASE_MAP.get(s, s)


def name_similarity(a: str, b: str) -> float:
    """0..1 similarity built from exact, containment, prefix and edit-distance evidence."""
    na, nb = normalize_name(a), normalize_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    sa, sb = set(na.split()), set(nb.split())
    inter = len(sa & sb)
    score = 0.9 * SequenceMatcher(None, na, nb).ratio()
    if inter:
        score = max(score, 0.6 * inter / min(len(sa), len(sb)) + 0.35 * inter / len(sa | sb))
    else:
        for x in sa:
            for y in sb:
                if min(len(x), len(y)) >= 4 and (x.startswith(y) or y.startswith(x)):
                    score = max(score, 0.8)
    return float(min(score, 0.99))


def match_names(sources: Sequence[str], targets: Sequence[str], threshold: float = 0.6,
                overrides: Optional[Mapping[str, str]] = None) -> Dict[str, Optional[str]]:
    """One-to-one name matching via the Hungarian algorithm on name similarity.

    Exact names and user overrides are fixed first. Within one league-season both
    sources usually have the same teams, so the optimal assignment is right even for
    names that look nothing alike ('Wolves' / 'Wolverhampton Wanderers').
    """
    from scipy.optimize import linear_sum_assignment

    targets = list(dict.fromkeys(targets))
    result: Dict[str, Optional[str]] = {}
    used = set()
    remaining = []
    for s in dict.fromkeys(sources):
        if overrides and s in overrides:
            result[s] = overrides[s]
            used.add(overrides[s])
        elif s in targets:
            result[s] = s
            used.add(s)
        else:
            remaining.append(s)
    free = [t for t in targets if t not in used]
    if remaining and free:
        sim = np.array([[name_similarity(s, t) for t in free] for s in remaining])
        rows, cols = linear_sum_assignment(-sim)
        for i, j in zip(rows, cols):
            result[remaining[i]] = free[j] if sim[i, j] >= threshold else None
    for s in remaining:
        result.setdefault(s, None)
    return result


def display_name(name: str) -> str:
    """Readable name for clubs we only see in Europe: drop leading/trailing club tokens."""
    words = str(name).split()
    affix = {"FC", "AFC", "SK", "FK", "PAE", "SFP", "KV", "BK", "CF", "SC", "AS", "AC", "SSC", "GNK", "NK", "HNK", "PFC"}
    while len(words) > 1 and words[0].strip(".").upper() in affix:
        words = words[1:]
    while len(words) > 1 and words[-1].strip(".").upper() in affix:
        words = words[:-1]
    return " ".join(words)


def load_aliases(path: Path = ALIAS_FILE) -> Dict[str, str]:
    """Optional user overrides: CSV with columns source_name,canonical_name."""
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return dict(zip(df["source_name"].astype(str).str.strip(), df["canonical_name"].astype(str).str.strip()))


# ======================================================================================
# Parsers (pure functions: text/JSON in, canonical DataFrame out)
# ======================================================================================

FDCO_ODDS: Dict[str, Tuple[str, ...]] = {
    "odds_home": ("PSH", "PH", "AvgH", "BbAvH", "B365H"),
    "odds_draw": ("PSD", "PD", "AvgD", "BbAvD", "B365D"),
    "odds_away": ("PSA", "PA", "AvgA", "BbAvA", "B365A"),
    "odds_close_home": ("PSCH", "AvgCH", "B365CH"),
    "odds_close_draw": ("PSCD", "AvgCD", "B365CD"),
    "odds_close_away": ("PSCA", "AvgCA", "B365CA"),
    "max_home": ("MaxH", "BbMxH"), "max_draw": ("MaxD", "BbMxD"), "max_away": ("MaxA", "BbMxA"),
    "odds_over25": ("P>2.5", "Avg>2.5", "BbAv>2.5", "B365>2.5"),
    "odds_under25": ("P<2.5", "Avg<2.5", "BbAv<2.5", "B365<2.5"),
    "odds_close_over25": ("PC>2.5", "AvgC>2.5", "B365C>2.5"),
    "odds_close_under25": ("PC<2.5", "AvgC<2.5", "B365C<2.5"),
}


def _coalesce(raw: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    """First non-missing value across candidate columns, row by row (odds must be > 1)."""
    out = pd.Series(np.nan, index=raw.index, dtype=float)
    for c in candidates:
        if c in raw.columns:
            vals = pd.to_numeric(raw[c], errors="coerce")
            out = out.fillna(vals.where(vals > 1.0))
    return out


def _parse_uk_dates(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    short = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    return d.fillna(short)


def parse_fdco_csv(text: str, season_start: Optional[int] = None, league: Optional[str] = None,
                   country: Optional[str] = None) -> pd.DataFrame:
    """football-data.co.uk season (or fixtures) CSV -> canonical frame with odds."""
    raw = pd.read_csv(io.StringIO(text), on_bad_lines="skip", low_memory=False)
    raw.columns = [str(c).strip().lstrip("﻿") for c in raw.columns]
    hcol = "HomeTeam" if "HomeTeam" in raw.columns else "Home"
    acol = "AwayTeam" if "AwayTeam" in raw.columns else "Away"
    hgc = "FTHG" if "FTHG" in raw.columns else "HG"
    agc = "FTAG" if "FTAG" in raw.columns else "AG"
    raw = raw.dropna(subset=[hcol, acol]).reset_index(drop=True)
    dates = _parse_uk_dates(raw["Date"].astype(str).str.strip())
    div = raw["Div"].astype(str).str.strip() if "Div" in raw.columns else pd.Series(league, index=raw.index)
    out = pd.DataFrame({
        DATE: dates,
        "time": raw["Time"].astype(str) if "Time" in raw.columns else "",
        SEASON: season_label(season_start) if season_start is not None else
        dates.map(lambda d: season_label(d.year if d.month >= 7 else d.year - 1) if pd.notna(d) else ""),
        "league": league if league is not None else div,
        COMPETITION: "league", "stage": "",
        HOME: raw[hcol].astype(str).str.strip(), AWAY: raw[acol].astype(str).str.strip(),
        HG: pd.to_numeric(raw[hgc], errors="coerce") if hgc in raw.columns else np.nan,
        AG: pd.to_numeric(raw[agc], errors="coerce") if agc in raw.columns else np.nan,
        NEUTRAL: 0,
        "home_country": country if country else div.map(lambda d: DOMESTIC.get(d, ("", None))[0]),
        "away_country": country if country else div.map(lambda d: DOMESTIC.get(d, ("", None))[0]),
        "source": "football-data.co.uk",
    })
    for col, cands in FDCO_ODDS.items():
        out[col] = _coalesce(raw, cands)
    return out.dropna(subset=[DATE]).reset_index(drop=True)


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _decode_understat_js(s: str):
    """Understat embeds JSON as hex-escaped strings: JSON.parse('\\x5B...')."""
    decoded = codecs.decode(s, "unicode_escape")
    try:
        decoded = decoded.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return json.loads(decoded)


def understat_from_html(html: str) -> Optional[dict]:
    """Legacy fallback: pull datesData/teamsData out of the league page HTML."""
    out = {}
    for var, key in (("datesData", "dates"), ("teamsData", "teams")):
        m = re.search(rf"var\s+{var}\s*=\s*JSON\.parse\('(.*?)'\)", html, flags=re.S)
        if m:
            out[key] = _decode_understat_js(m.group(1))
    return out if out.get("dates") else None


def parse_understat(data: Mapping) -> pd.DataFrame:
    """Understat league JSON ('dates' + 'teams') -> match-level xG, npxG and deep completions.

    'dates' gives every fixture with goals and xG; npxG and deep completions come from
    each team's per-match 'history' (joined on team and date).
    """
    rows = []
    for e in data.get("dates") or data.get("datesData") or []:
        is_result = e.get("isResult") in (True, "true", 1, "1")
        dt = pd.to_datetime(e.get("datetime"), errors="coerce")
        goals, xg = e.get("goals") or {}, e.get("xG") or {}
        rows.append({
            "us_datetime": dt, "us_date": dt.normalize() if pd.notna(dt) else pd.NaT,
            "us_home": e["h"]["title"], "us_away": e["a"]["title"], "is_result": is_result,
            HG: _num(goals.get("h")) if is_result else np.nan,
            AG: _num(goals.get("a")) if is_result else np.nan,
            HXG: _num(xg.get("h")) if is_result else np.nan,
            AXG: _num(xg.get("a")) if is_result else np.nan,
        })
    m = pd.DataFrame(rows)
    if m.empty:
        return m

    teams = data.get("teams") or data.get("teamsData") or {}
    hist = []
    for t in (teams.values() if isinstance(teams, dict) else teams):
        for h in t.get("history", []) or []:
            hist.append({"team": t.get("title"), "us_date": pd.to_datetime(h.get("date"), errors="coerce").normalize(),
                         "npxg": _num(h.get("npxG")), "npxga": _num(h.get("npxGA")),
                         "deep": _num(h.get("deep")), "deep_allowed": _num(h.get("deep_allowed"))})
    if hist:
        hdf = pd.DataFrame(hist).drop_duplicates(["team", "us_date"])
        m = m.merge(hdf.rename(columns={"team": "us_home", "npxg": HNPXG, "npxga": ANPXG,
                                        "deep": "home_deep", "deep_allowed": "away_deep"}),
                    on=["us_home", "us_date"], how="left")
    for c in (HNPXG, ANPXG, "home_deep", "away_deep"):
        if c not in m.columns:
            m[c] = np.nan
    return m


def parse_openfootball_json(data: Mapping) -> pd.DataFrame:
    """openfootball football.json season file -> fixtures/results frame."""
    rows = []
    for mt in data.get("matches", []):
        score = mt.get("score")
        ft = score if isinstance(score, list) else (score or {}).get("ft")      # both shapes occur
        ft = ft if isinstance(ft, list) and len(ft) == 2 and None not in ft else None
        t1, t2 = mt.get("team1"), mt.get("team2")
        rows.append({DATE: pd.to_datetime(mt.get("date"), errors="coerce"), "time": mt.get("time", ""),
                     HOME: t1["name"] if isinstance(t1, dict) else t1,
                     AWAY: t2["name"] if isinstance(t2, dict) else t2,
                     HG: float(ft[0]) if ft else np.nan, AG: float(ft[1]) if ft else np.nan,
                     "stage": mt.get("round", ""), "is_result": bool(ft)})
    return pd.DataFrame(rows)


_MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                                        "Sep", "Oct", "Nov", "Dec"], start=1)}
_CL_DATE = re.compile(r"^\s+(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})(?:\s+(\d{4}))?\s*$")
_CL_MATCH = re.compile(r"^\s+(?:(\d{1,2}[:.]\d{2})\s+)?(?P<home>.+?)\s+\((?P<hc>[A-Z]{3})\)\s+v\s+"
                       r"(?P<away>.+?)\s+\((?P<ac>[A-Z]{3})\)\s*(?P<rest>.*)$")


def parse_openfootball_cl_txt(text: str) -> pd.DataFrame:
    """openfootball Champions League Football.TXT -> frame of 90-minute results.

    Score formats handled: '2-1 (1-0)', '0-0', '3-2 a.e.t. (3-0, 1-0)' and
    '4-3 pen. 1-1 a.e.t. (1-1, 0-1)'. After extra time the 90-minute score is the
    first one in brackets, which is what a 1X2 model (and the 1X2 market) settles on.
    """
    m = re.search(r"(\d{4})/(\d{2})", text)
    start = int(m.group(1)) if m else None
    stage, cur, rows = "", None, []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("="):
            continue
        if s[0] in "▪»":
            stage = s.lstrip("▪» ").strip()
            continue
        dm = _CL_DATE.match(line)
        if dm:
            mon, day = _MONTHS[dm.group(1)], int(dm.group(2))
            year = int(dm.group(3)) if dm.group(3) else (start if mon >= 7 else start + 1)
            cur = pd.Timestamp(year=year, month=mon, day=day)
            continue
        mm = _CL_MATCH.match(line)
        if not mm or cur is None:
            continue
        rest = mm.group("rest")
        if "a.e.t" in rest:
            sc = re.search(r"\((\d+)-(\d+)", rest)
        else:
            sc = re.search(r"(\d+)-(\d+)", rest)
        rows.append({DATE: cur, "time": (mm.group(1) or "").replace(".", ":"), "stage": stage,
                     HOME: mm.group("home").strip(), AWAY: mm.group("away").strip(),
                     "home_country": mm.group("hc"), "away_country": mm.group("ac"),
                     HG: float(sc.group(1)) if sc else np.nan, AG: float(sc.group(2)) if sc else np.nan,
                     NEUTRAL: int(stage.split(",")[-1].strip().lower() == "final"),
                     "is_result": bool(sc)})
    return pd.DataFrame(rows)


def parse_fdorg_matches(data: Mapping) -> pd.DataFrame:
    """football-data.org v4 matches -> frame. Uses `regularTime` (the 90-minute score)
    when a tie went to extra time, because `fullTime` then includes extra time and
    shoot-out goals."""
    rows = []
    for mt in data.get("matches", []):
        home, away = (mt.get("homeTeam") or {}).get("name"), (mt.get("awayTeam") or {}).get("name")
        if not home or not away:
            continue                                   # undecided knockout slots
        score = mt.get("score") or {}
        reg = score.get("regularTime") if score.get("duration", "REGULAR") != "REGULAR" else None
        ft = reg or score.get("fullTime") or {}
        finished = mt.get("status") in ("FINISHED", "AWARDED")
        hg = ft.get("home", ft.get("homeTeam")) if finished else None
        ag = ft.get("away", ft.get("awayTeam")) if finished else None
        utc = pd.to_datetime(mt.get("utcDate"), errors="coerce", utc=True)
        rows.append({DATE: utc.tz_convert("Europe/London").tz_localize(None).normalize() if pd.notna(utc) else pd.NaT,
                     "time": utc.tz_convert("Europe/London").strftime("%H:%M") if pd.notna(utc) else "",
                     "stage": mt.get("stage", ""), HOME: home, AWAY: away,
                     HG: _num(hg), AG: _num(ag), NEUTRAL: int(mt.get("stage") == "FINAL"),
                     "is_result": finished and hg is not None})
    return pd.DataFrame(rows)


def parse_fdorg_team_areas(data: Mapping) -> Dict[str, str]:
    out = {}
    for t in data.get("teams", []):
        area = t.get("area") or {}
        code = AREA_TO_CODE.get(area.get("name", ""), AREA_TO_CODE.get(area.get("code", ""), area.get("code", "")))
        if t.get("name"):
            out[t["name"]] = code
    return out


def parse_clubelo(text: str) -> pd.DataFrame:
    """ClubElo date snapshot CSV (Rank,Club,Country,Level,Elo,From,To)."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"club": "club", "elo": "elo"})
    df["elo"] = pd.to_numeric(df["elo"], errors="coerce")
    return df.dropna(subset=["club", "elo"])[["club", "country", "level", "elo"]]


# ======================================================================================
# Pipeline
# ======================================================================================

@dataclass
class BuildReport:
    league: str
    mode: str = "live"
    warnings: List[str] = field(default_factory=list)
    sources: Dict[str, int] = field(default_factory=dict)
    name_map: Dict[str, str] = field(default_factory=dict)
    unmatched: List[str] = field(default_factory=list)

    def warn(self, msg: str) -> None:
        log.warning("[%s] %s", self.league, msg)
        self.warnings.append(msg)

    def count(self, source: str, n: int) -> None:
        self.sources[source] = self.sources.get(source, 0) + int(n)


class Pipeline:
    def __init__(self, client: Optional[HttpClient] = None, seasons: Optional[Sequence[int]] = None,
                 api_key: Optional[str] = None, today: Optional[date] = None,
                 out_dir: Path = PROCESSED_DIR):
        self.client = client or HttpClient()
        self.today = today or date.today()
        self.seasons = list(seasons or default_seasons(4, self.today))
        self.api_key = api_key if api_key is not None else os.getenv("FOOTBALL_DATA_API_KEY", "").strip() or None
        self.out_dir = Path(out_dir)
        self.aliases = load_aliases()
        self._clubelo: Dict[str, Optional[pd.DataFrame]] = {}

    def _immutable(self, season: int) -> bool:
        return season < current_season_start(self.today)

    # ---------------------------------------------------------------- sources
    def fdco_season(self, div: str, season: int) -> Optional[pd.DataFrame]:
        text = self.client.get_text(FDCO_SEASON_URL.format(code=season_code(season), div=div),
                                    f"fdco/{season_code(season)}_{div}.csv", immutable=self._immutable(season),
                                    validate=lambda t: "HomeTeam" in t[:400] or "Home" in t[:400])
        if not text:
            return None
        country = DOMESTIC.get(div, ("", None))[0]
        return parse_fdco_csv(text, season, league=div, country=country)

    def fdco_fixtures(self) -> Optional[pd.DataFrame]:
        text = self.client.get_text(FDCO_FIXTURES_URL, "fdco/fixtures.csv", max_age_hours=3,
                                    validate=lambda t: "HomeTeam" in t[:400])
        return parse_fdco_csv(text) if text else None

    def understat_season(self, slug: str, season: int) -> Optional[pd.DataFrame]:
        immutable = self._immutable(season)
        text = self.client.get_text(
            UNDERSTAT_API_URL.format(league=slug, season=season), f"understat/{slug}_{season}.json",
            headers={"X-Requested-With": "XMLHttpRequest",
                     "Referer": UNDERSTAT_PAGE_URL.format(league=slug, season=season)},
            immutable=immutable, validate=lambda t: t.lstrip().startswith("{") and '"dates"' in t)
        data = None
        if text:
            data = json.loads(text)
        else:
            html = self.client.get_text(UNDERSTAT_PAGE_URL.format(league=slug, season=season),
                                        f"understat/{slug}_{season}.html", immutable=immutable,
                                        validate=lambda t: "datesData" in t)
            data = understat_from_html(html) if html else None
        return parse_understat(data) if data else None

    def fdorg_season(self, code: str, season: int) -> Optional[pd.DataFrame]:
        if not self.api_key:
            return None
        hdr = {"X-Auth-Token": self.api_key}
        text = self.client.get_text(FDORG_MATCHES_URL.format(code=code, season=season),
                                    f"fdorg/{code}_{season}.json", headers=hdr,
                                    immutable=self._immutable(season), validate=lambda t: '"matches"' in t)
        if not text:
            return None
        df = parse_fdorg_matches(json.loads(text))
        teams_text = self.client.get_text(FDORG_TEAMS_URL.format(code=code, season=season),
                                          f"fdorg/{code}_{season}_teams.json", headers=hdr,
                                          immutable=self._immutable(season), max_age_hours=24 * 7,
                                          validate=lambda t: '"teams"' in t)
        areas = parse_fdorg_team_areas(json.loads(teams_text)) if teams_text else {}
        df["home_country"] = df[HOME].map(areas).astype(object).where(df[HOME].isin(areas.keys()), "")
        df["away_country"] = df[AWAY].map(areas).astype(object).where(df[AWAY].isin(areas.keys()), "")
        return df

    def openfootball_season(self, stem: str, season: int) -> Optional[pd.DataFrame]:
        text = self.client.get_text(OPENFOOTBALL_JSON_URL.format(season=season_label(season), stem=stem),
                                    f"openfootball/{season_label(season)}_{stem}.json",
                                    immutable=self._immutable(season), max_age_hours=12,
                                    validate=lambda t: '"matches"' in t)
        return parse_openfootball_json(json.loads(text)) if text else None

    def openfootball_cl(self, season: int) -> Optional[pd.DataFrame]:
        text = self.client.get_text(OPENFOOTBALL_CL_URL.format(season=season_label(season)),
                                    f"openfootball/{season_label(season)}_cl.txt",
                                    immutable=self._immutable(season), max_age_hours=12,
                                    validate=lambda t: "Champions League" in t[:300])
        return parse_openfootball_cl_txt(text) if text else None

    def clubelo_snapshot(self, day: date) -> Optional[pd.DataFrame]:
        key = day.isoformat()
        if key not in self._clubelo:
            text = self.client.get_text(CLUBELO_URL.format(day=key), f"clubelo/{key}.csv",
                                        immutable=day < self.today, max_age_hours=24,
                                        validate=lambda t: t.startswith("Rank"))
            self._clubelo[key] = parse_clubelo(text) if text else None
        return self._clubelo[key]

    # ---------------------------------------------------------------- helpers
    def _merge_xg(self, results: pd.DataFrame, us: pd.DataFrame, report: BuildReport) -> pd.DataFrame:
        """Attach Understat xG to football-data.co.uk results of the same league-season."""
        teams = sorted(set(results[HOME]) | set(results[AWAY]))
        names = match_names(sorted(set(us["us_home"]) | set(us["us_away"])), teams, threshold=0.4,
                            overrides=self.aliases)
        bad = [k for k, v in names.items() if v is None]
        if bad:
            report.warn(f"Understat names not matched: {bad}")
        played = us[us["is_result"]].assign(**{HOME: us["us_home"].map(names), AWAY: us["us_away"].map(names)})
        played = played.dropna(subset=[HOME, AWAY])
        cols = [HOME, AWAY, "us_date", HXG, AXG, HNPXG, ANPXG, "home_deep", "away_deep"]
        merged = results.drop(columns=[c for c in cols[3:] if c in results.columns]).merge(
            played[cols].drop_duplicates([HOME, AWAY]), on=[HOME, AWAY], how="left")
        far = (merged["us_date"] - merged[DATE]).abs() > pd.Timedelta(days=3)
        merged.loc[far, cols[3:]] = np.nan
        report.count("understat", int(merged[HXG].notna().sum()))
        return merged.drop(columns=["us_date"])

    def _seeds(self, teams_first_season: Mapping[str, Tuple[int, str]], report: BuildReport) -> pd.DataFrame:
        """ClubElo rating for each team at the start of the season it first appears.
        teams_first_season: {team: (season_start, country_code)}."""
        rows = []
        by_key: Dict[Tuple[int, str], List[str]] = {}
        for team, (season, country) in teams_first_season.items():
            by_key.setdefault((season, country), []).append(team)
        for (season, country), teams in sorted(by_key.items()):
            snap = self.clubelo_snapshot(date(season, 7, 15))
            if snap is None:
                continue
            pool = snap[snap["country"] == country]
            if pool.empty:
                continue
            mapping = match_names(teams, pool["club"].tolist(), threshold=0.55)
            elo = dict(zip(pool["club"], pool["elo"]))
            for team in teams:
                club = mapping.get(team)
                if club is not None:
                    rows.append({"team": team, "elo": float(elo[club]), "clubelo_name": club,
                                 "country": country, "snapshot": f"{season}-07-15"})
        seeds = pd.DataFrame(rows, columns=["team", "elo", "clubelo_name", "country", "snapshot"])
        if len(teams_first_season):
            report.count("clubelo", len(seeds))
            missing = len(teams_first_season) - len(seeds)
            if missing:
                report.warn(f"No ClubElo seed for {missing} of {len(teams_first_season)} teams")
        return seeds

    def _fixtures(self, spec: LeagueSpec, current: pd.DataFrame, report: BuildReport) -> pd.DataFrame:
        """Upcoming fixtures from every available source, names mapped onto the results' names."""
        season = current_season_start(self.today)
        teams = sorted(set(current[HOME]) | set(current[AWAY])) if len(current) else []
        played = set(zip(current.loc[current[HG].notna(), HOME], current.loc[current[HG].notna(), AWAY]))
        frames = []

        fx = self.fdco_fixtures() if spec.fd_code else None
        if fx is not None:
            fx = fx[fx["league"] == spec.fd_code].assign(source="football-data.co.uk", priority=0)
            frames.append(fx)
        if spec.fdorg_code and self.api_key and spec.key != "UCL":
            fo = self.fdorg_season(spec.fdorg_code, season)
            if fo is not None:
                frames.append(fo[~fo["is_result"]].assign(source="football-data.org", priority=1))
        if spec.understat:
            us = self.understat_season(spec.understat, season)
            if us is not None:
                up = us[~us["is_result"]].rename(columns={"us_home": HOME, "us_away": AWAY, "us_date": DATE})
                frames.append(up.assign(source="understat", priority=2, time=up["us_datetime"].dt.strftime("%H:%M")))
        if spec.openfootball:
            of = self.openfootball_season(spec.openfootball, season)
            if of is not None:
                frames.append(of[~of["is_result"]].assign(source="openfootball", priority=3))

        out = []
        for f in frames:
            if f.empty or not teams:
                continue
            names = match_names(sorted(set(f[HOME]) | set(f[AWAY])), teams, threshold=0.45, overrides=self.aliases)
            g = f.assign(**{HOME: f[HOME].map(names), AWAY: f[AWAY].map(names)}).dropna(subset=[HOME, AWAY])
            out.append(g)
        if not out:
            return pd.DataFrame(columns=FIXTURE_COLUMNS)
        fx = pd.concat(out, ignore_index=True)
        fx[DATE] = pd.to_datetime(fx[DATE])
        fx = fx[fx[DATE] >= pd.Timestamp(self.today)]
        fx = fx[[(h, a) not in played for h, a in zip(fx[HOME], fx[AWAY])]]
        # Keep the best source per pairing, but take odds from football-data.co.uk when present.
        fx = fx.sort_values(["priority", DATE]).drop_duplicates([HOME, AWAY], keep="first")
        fx = fx.assign(league=spec.key, neutral=0)
        for c in FIXTURE_COLUMNS:
            if c not in fx.columns:
                fx[c] = np.nan
        report.count("fixtures", len(fx))
        return fx.sort_values([DATE, "time"]).reset_index(drop=True)[FIXTURE_COLUMNS]

    # ---------------------------------------------------------------- builders
    def build_domestic(self, spec: LeagueSpec) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, BuildReport]:
        report = BuildReport(spec.key)
        seasons = []
        for season in self.seasons:
            df = self.fdco_season(spec.fd_code, season)
            if df is None:
                report.warn(f"football-data.co.uk {spec.fd_code} {season_label(season)} unavailable")
                continue
            report.count("football-data.co.uk", len(df))
            if spec.understat:
                us = self.understat_season(spec.understat, season)
                if us is None or us.empty:
                    report.warn(f"Understat {spec.understat} {season_label(season)} unavailable: goals only")
                else:
                    df = self._merge_xg(df, us, report)
            seasons.append(df.assign(league=spec.key))
        if not seasons:
            raise RuntimeError(f"No data could be fetched for {spec.key}")
        matches = _finalise_matches(pd.concat(seasons, ignore_index=True))
        cur = matches[matches[SEASON] == season_label(current_season_start(self.today))]
        fixtures = self._fixtures(spec, cur, report)
        first = _first_seasons(matches, default_country=spec.country)
        seeds = self._seeds(first, report)
        return matches, fixtures, seeds, report

    def build_ucl(self, spec: LeagueSpec) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, BuildReport]:
        report = BuildReport(spec.key)
        domestic = []
        for div in spec.feeders:
            country, slug = DOMESTIC[div]
            for season in self.seasons:
                df = self.fdco_season(div, season)
                if df is None:
                    report.warn(f"football-data.co.uk {div} {season_label(season)} unavailable")
                    continue
                if slug:
                    us = self.understat_season(slug, season)
                    if us is not None and not us.empty:
                        df = self._merge_xg(df, us, report)
                domestic.append(df)
                report.count("football-data.co.uk", len(df))
        if not domestic:
            raise RuntimeError("No domestic feeder data: cannot build the cross-league model")
        dom = pd.concat(domestic, ignore_index=True)

        ucl_frames = []
        for season in self.seasons:
            u = self.fdorg_season(spec.fdorg_code, season)
            src = "football-data.org"
            if u is None:
                u, src = self.openfootball_cl(season), "openfootball"
            if u is None:
                report.warn(f"No Champions League data for {season_label(season)}"
                            + ("" if self.api_key else " (add FOOTBALL_DATA_API_KEY for current-season results)"))
                continue
            report.count(src, int(u["is_result"].sum()))
            ucl_frames.append(u.assign(source=src, **{SEASON: season_label(season)}))
        if not ucl_frames:
            raise RuntimeError("No Champions League match data available")
        ucl = pd.concat(ucl_frames, ignore_index=True)

        # Map every European name onto the domestic name for the same country.
        dom_by_country: Dict[str, List[str]] = {}
        for c, grp in pd.concat([dom[[HOME, "home_country"]].set_axis(["team", "country"], axis=1),
                                 dom[[AWAY, "away_country"]].set_axis(["team", "country"], axis=1)]).groupby("country"):
            dom_by_country[c] = sorted(grp["team"].unique())
        pairs = pd.concat([ucl[[HOME, "home_country"]].set_axis(["team", "country"], axis=1),
                           ucl[[AWAY, "away_country"]].set_axis(["team", "country"], axis=1)]).drop_duplicates()
        pairs["country"] = pairs["country"].map(lambda c: AREA_TO_CODE.get(c, c))
        mapping: Dict[str, str] = {}
        registry: Dict[str, str] = {}             # normalised -> display name for Europe-only clubs
        for country, grp in pairs.groupby("country"):
            names = sorted(grp["team"].unique())
            found = match_names(names, dom_by_country.get(country, []), threshold=0.6, overrides=self.aliases)
            for n in names:
                if found.get(n):
                    mapping[n] = found[n]
                else:
                    key = normalize_name(n)
                    mapping[n] = registry.setdefault(key, display_name(n))
                    if country in dom_by_country:
                        report.unmatched.append(f"{n} ({country})")
        report.name_map = {k: v for k, v in mapping.items() if k != v}
        ucl = ucl.assign(**{HOME: ucl[HOME].map(mapping), AWAY: ucl[AWAY].map(mapping),
                            "home_country": ucl["home_country"].map(lambda c: AREA_TO_CODE.get(c, c)),
                            "away_country": ucl["away_country"].map(lambda c: AREA_TO_CODE.get(c, c)),
                            "league": "UCL", COMPETITION: "continental"})

        ucl["is_result"] = ucl["is_result"].astype(bool)
        played = ucl[ucl["is_result"]]
        upcoming = ucl[~ucl["is_result"] & (pd.to_datetime(ucl[DATE]) >= pd.Timestamp(self.today))]
        matches = _finalise_matches(pd.concat([dom, played], ignore_index=True))
        # Hybrid xG: real xG where Understat has it, actual goals elsewhere (an unbiased but
        # noisier measurement of the same scoring rate). npxG is dropped so the model uses
        # one consistent target (all-goals xG) across leagues.
        matches["xg_real"] = matches[HXG].notna() & matches[AXG].notna()
        matches[HXG] = matches[HXG].fillna(matches[HG])
        matches[AXG] = matches[AXG].fillna(matches[AG])
        matches[HNPXG] = np.nan
        matches[ANPXG] = np.nan

        fixtures = upcoming.assign(league="UCL")
        for c in FIXTURE_COLUMNS:
            if c not in fixtures.columns:
                fixtures[c] = np.nan
        fixtures = fixtures.sort_values([DATE, "time"]).reset_index(drop=True)[FIXTURE_COLUMNS]
        report.count("fixtures", len(fixtures))
        seeds = self._seeds(_first_seasons(matches), report)
        return matches, fixtures, seeds, report

    # ---------------------------------------------------------------- orchestration
    def run(self, keys: Sequence[str]) -> Dict[str, BuildReport]:
        reports = {}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for key in keys:
            spec = LEAGUES[key]
            t0 = time.time()
            log.info("Building %s (%s), seasons %s", key, spec.name, [season_label(s) for s in self.seasons])
            try:
                if spec.cross_league:
                    matches, fixtures, seeds, report = self.build_ucl(spec)
                else:
                    matches, fixtures, seeds, report = self.build_domestic(spec)
            except Exception as exc:              # keep going with the other leagues
                report = BuildReport(key, mode="failed")
                report.warn(f"Build failed: {exc}. The app will use cached or sample data.")
                reports[key] = report
                continue
            save_league(self.out_dir, key, matches, fixtures, seeds, _meta(spec, matches, fixtures, seeds, report, self))
            log.info("%s: %d matches, %d fixtures in %.0fs", key, len(matches), len(fixtures), time.time() - t0)
            reports[key] = report
        log.info("HTTP: %s", self.client.stats)
        return reports


def _first_seasons(matches: pd.DataFrame, default_country: str = "") -> Dict[str, Tuple[int, str]]:
    long = pd.concat([matches[[DATE, HOME, "home_country"]].set_axis([DATE, "team", "country"], axis=1),
                      matches[[DATE, AWAY, "away_country"]].set_axis([DATE, "team", "country"], axis=1)])
    long = long.sort_values(DATE).drop_duplicates("team")
    out = {}
    for _, r in long.iterrows():
        d = pd.Timestamp(r[DATE])
        out[r["team"]] = (d.year if d.month >= 7 else d.year - 1, r["country"] or default_country)
    return out


def _finalise_matches(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in MATCH_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df[DATE] = pd.to_datetime(df[DATE])
    df = df[df[HG].notna() & df[AG].notna()]
    df[HG], df[AG] = df[HG].astype(int), df[AG].astype(int)
    df[NEUTRAL] = df[NEUTRAL].fillna(0).astype(int)
    df[COMPETITION] = df[COMPETITION].fillna("league")
    df = df.drop_duplicates([DATE, HOME, AWAY]).sort_values([DATE, HOME]).reset_index(drop=True)
    return df[MATCH_COLUMNS]


def _meta(spec: LeagueSpec, matches: pd.DataFrame, fixtures: pd.DataFrame, seeds: pd.DataFrame,
          report: BuildReport, pipe: Optional[Pipeline]) -> dict:
    real_xg = matches["xg_real"] if matches["xg_real"].notna().any() else matches[HXG].notna()
    return {
        "league": spec.key, "name": spec.name, "mode": report.mode,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "seasons": sorted(matches[SEASON].dropna().unique().tolist()),
        "n_matches": int(len(matches)),
        "n_continental": int((matches[COMPETITION] == "continental").sum()),
        "first_date": str(matches[DATE].min().date()) if len(matches) else None,
        "last_result": str(matches[DATE].max().date()) if len(matches) else None,
        "xg_coverage": round(float(real_xg.astype(bool).mean()), 3) if len(matches) else 0.0,
        "n_fixtures": int(len(fixtures)), "n_elo_seeds": int(len(seeds)),
        "sources": report.sources, "warnings": report.warnings, "name_map": report.name_map,
        "unmatched": sorted(set(report.unmatched)),
        "api_key_used": bool(pipe and pipe.api_key),
    }


# ======================================================================================
# Storage and loading
# ======================================================================================

def save_league(out_dir: Path, key: str, matches: pd.DataFrame, fixtures: pd.DataFrame,
                seeds: pd.DataFrame, meta: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = matches.copy()
    m[DATE] = pd.to_datetime(m[DATE]).dt.strftime("%Y-%m-%d")
    m.to_csv(out_dir / f"{key}_matches.csv", index=False)
    f = fixtures.copy()
    if len(f):
        f[DATE] = pd.to_datetime(f[DATE]).dt.strftime("%Y-%m-%d")
    f.to_csv(out_dir / f"{key}_fixtures.csv", index=False)
    seeds.to_csv(out_dir / f"{key}_elo_seed.csv", index=False)
    (out_dir / f"{key}_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


@dataclass
class LeagueData:
    key: str
    matches: pd.DataFrame
    fixtures: pd.DataFrame
    seeds: Dict[str, float]
    meta: dict
    mode: str                      # "live" or "sample"


def load_league_data(key: str, prefer: str = "auto") -> LeagueData:
    """Processed live data if it exists (prefer='auto' or 'live'), else the sample."""
    candidates = []
    if prefer in ("auto", "live"):
        candidates.append((PROCESSED_DIR, "live"))
    if prefer in ("auto", "sample"):
        candidates.append((SAMPLE_DIR, "sample"))
    for folder, mode in candidates:
        path = folder / f"{key}_matches.csv"
        if path.exists():
            matches = pd.read_csv(path, parse_dates=[DATE], low_memory=False)
            fx_path = folder / f"{key}_fixtures.csv"
            fixtures = pd.read_csv(fx_path, parse_dates=[DATE]) if fx_path.exists() else pd.DataFrame(columns=FIXTURE_COLUMNS)
            seed_path = folder / f"{key}_elo_seed.csv"
            seeds = {}
            if seed_path.exists():
                sd = pd.read_csv(seed_path)
                if len(sd):
                    seeds = dict(zip(sd["team"].astype(str), sd["elo"].astype(float)))
            meta_path = folder / f"{key}_meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            meta["mode"] = mode
            return LeagueData(key, matches, fixtures, seeds, meta, mode)
    if prefer in ("auto", "sample"):
        build_sample_data()
        return load_league_data(key, prefer="sample")
    raise FileNotFoundError(f"No processed data for {key}: run `python -m engine.data_pipeline update`")


# ======================================================================================
# Synthetic sample world (offline mode)
# ======================================================================================

_SAMPLE_TOWNS = [
    "Ashby", "Brackwell", "Corrington", "Dunmere", "Elmsford", "Farrowdale", "Glenhurst", "Harlow Vale",
    "Ivybridge", "Kestrel Bay", "Larchmont", "Marlow Heath", "Northcliffe", "Oakhaven", "Pembury",
    "Queensmere", "Redwater", "Stonebridge", "Thornbury", "Upton Mills", "Varden", "Westmarch",
    "Yarrow", "Alderley", "Blackmoor", "Caldermouth", "Drakesfield", "Easterby", "Fenwick", "Greystone",
    "Hollins", "Ironmoor", "Juniper Park", "Kingsmead", "Lowmoor", "Millbrook", "Newhaven", "Ormskirk Vale",
    "Pinewood", "Riverside", "Saltash", "Tidewell", "Underhill", "Valemouth", "Whitcombe", "Brightwater",
    "Clearwell", "Dunwick", "Eastbrook", "Foxley", "Glenmoor", "Hartfield", "Inverlee", "Kilbride Moor",
    "Lochwood", "Mossburn", "Nethercairn", "Portallan", "Rossholm", "Strathmuir", "Torrance Bay",
    "Almadora", "Benavera", "Castellar", "Dorvalle", "Esmeral", "Fuentera", "Galvarra", "Hontoria",
    "Isarberg", "Jagenfeld", "Kaltenau", "Lindwald", "Morsbach", "Neustein", "Oberhain", "Rotenfels",
    "Ambleford", "Bramhall Cross", "Coldharbour", "Dovercourt Vale", "Edgecombe", "Frostfield",
    "Gatewick", "Hollowmere", "Irondale", "Kirkhaven", "Lunsford", "Mirefield", "Netherby",
    "Oxlade", "Penhallow", "Ravensworth", "Sandmere", "Tarnside", "Wexcombe", "Yelland",
]
_SUFFIXES = ["United", "City", "Rovers", "Athletic", "Town", "Wanderers", "Albion", "FC"]


def build_sample_data(out_dir: Path = SAMPLE_DIR, seed: int = 2024, end: str = "2026-12-06") -> None:
    """Write a synthetic but realistic multi-league world to data/sample/.

    Five leagues on one strength scale (league offsets), drifting team strengths,
    Dixon-Coles scorelines, shot-level xG for three of them, bookmaker odds with a
    margin, and a continental competition linking the leagues. Every name is invented
    and the app labels this data SAMPLE.
    """
    rng = np.random.default_rng(seed)
    names = iter(rng.permutation(len(_SAMPLE_TOWNS)).tolist())
    end_ts = pd.Timestamp(end)
    leagues = {   # key: (country, n_teams, strength offset, has_xg, fd-style code)
        "EPL": ("ENG", 20, 0.22, True), "CHAMP": ("ENG", 20, -0.12, False), "SPL": ("SCO", 12, -0.20, False),
        "ESP": ("ESP", 16, 0.18, True), "GER": ("GER", 16, 0.14, True),
    }
    base, home_adv, rho = 0.16, 0.24, -0.10
    teams: Dict[str, Dict[str, object]] = {}
    for lg, (country, n, off, _) in leagues.items():
        for _ in range(n):
            t = f"{_SAMPLE_TOWNS[next(names)]} {_SUFFIXES[int(rng.integers(len(_SUFFIXES)))]}"
            teams[t] = {"league": lg, "country": country,
                        "s": np.array([off + rng.normal(0, 0.22), off + rng.normal(0, 0.20)])}

    def play(h: str, a: str, when: pd.Timestamp, league: str, comp: str, season: str, neutral: int = 0) -> dict:
        sh, sa = teams[h]["s"], teams[a]["s"]
        lam = math.exp(base + home_adv * (1 - neutral) + sh[0] - sa[1])
        mu = math.exp(base + sa[0] - sh[1])
        m = scoreline_matrix(lam, mu, rho, 10)
        p = {"home": np.tril(m, -1).sum(), "draw": np.trace(m), "away": np.triu(m, 1).sum()}
        tot = np.add.outer(np.arange(11), np.arange(11))
        p_over = m[tot > 2.5].sum()
        noise = np.exp(rng.normal(0, 0.06, 3))
        q = np.array([p["home"], p["draw"], p["away"]]) * noise
        q = q / q.sum() * 1.055
        close = np.array([p["home"], p["draw"], p["away"]]) * np.exp(rng.normal(0, 0.03, 3))
        close = close / close.sum() * 1.03
        ou = np.array([p_over, 1 - p_over]) * np.exp(rng.normal(0, 0.05, 2))
        ou = ou / ou.sum() * 1.05
        row = {DATE: when, "time": "15:00" if when.dayofweek == 5 else "20:00", SEASON: season, "league": league,
               COMPETITION: comp, "stage": "League phase" if comp == "continental" else "", HOME: h, AWAY: a,
               NEUTRAL: neutral, "home_country": teams[h]["country"], "away_country": teams[a]["country"],
               "odds_home": round(1 / q[0], 2), "odds_draw": round(1 / q[1], 2), "odds_away": round(1 / q[2], 2),
               "odds_close_home": round(1 / close[0], 2), "odds_close_draw": round(1 / close[1], 2),
               "odds_close_away": round(1 / close[2], 2), "max_home": round(1 / q[0] * 1.03, 2),
               "max_draw": round(1 / q[1] * 1.03, 2), "max_away": round(1 / q[2] * 1.03, 2),
               "odds_over25": round(1 / ou[0], 2), "odds_under25": round(1 / ou[1], 2), "source": "sample"}
        if when < end_ts:
            hg, ag = divmod(int(rng.choice(m.size, p=m.ravel())), m.shape[1])
            row.update({HG: hg, AG: ag})
            if leagues.get(teams[h]["league"], (0, 0, 0, False))[3] and teams[h]["league"] == teams[a]["league"]:
                hx, hn, _ = _simulate_xg(rng, lam)
                ax, an, _ = _simulate_xg(rng, mu)
                row.update({HXG: hx, AXG: ax, HNPXG: hn, ANPXG: an,
                            "home_deep": int(rng.poisson(4 * lam)), "away_deep": int(rng.poisson(4 * mu))})
        return row

    rows: List[dict] = []
    for s_idx, start_year in enumerate(range(2023, 2027)):
        season = season_label(start_year)
        first_sat = pd.Timestamp(f"{start_year}-08-01") + pd.offsets.Week(weekday=5)
        for t in teams.values():
            t["s"] = t["s"] + rng.normal(0, 0.06, 2)          # summer transfer window
        for lg in leagues:
            members = [t for t, v in teams.items() if v["league"] == lg]
            rounds = _round_robin(members, rng)
            for r, fixtures in enumerate(rounds):
                when = first_sat + pd.Timedelta(days=7 * r)
                for t in members:
                    teams[t]["s"] = teams[t]["s"] + rng.normal(0, 0.012, 2)
                for h, a in fixtures:
                    rows.append(play(h, a, when, lg, "league", season))
        # Continental competition: best sides from each league meet across leagues.
        elite = []
        for lg, k in (("EPL", 4), ("ESP", 4), ("GER", 4), ("SPL", 2)):
            members = [t for t, v in teams.items() if v["league"] == lg]
            elite += sorted(members, key=lambda t: -teams[t]["s"].sum())[:k]
        for md in range(6):
            when = first_sat + pd.Timedelta(days=52 + 14 * md)              # Tuesdays, late Sep-Dec
            order = list(rng.permutation(elite))
            for i in range(0, len(order) - 1, 2):
                h, a = order[i], order[i + 1]
                if teams[h]["league"] == teams[a]["league"]:
                    continue
                rows.append(play(h, a, when, "UCL", "continental", season))
        if start_year < 2026:
            best = sorted(elite, key=lambda t: -teams[t]["s"].sum())[:2]
            rows.append(play(best[0], best[1], pd.Timestamp(f"{start_year + 1}-05-30"), "UCL",
                             "continental", season, neutral=1))

    allm = pd.DataFrame(rows)
    last_results = allm[allm[DATE] < end_ts]
    future = allm[(allm[DATE] >= end_ts) & (allm[DATE] < end_ts + pd.Timedelta(days=28))]
    seeds = pd.DataFrame([{"team": t, "elo": round(1500 + 330 * float(v["s"].sum()) + rng.normal(0, 25), 1),
                           "clubelo_name": t, "country": v["country"], "snapshot": "2023-07-15"}
                          for t, v in teams.items()])
    out_dir = Path(out_dir)
    for key, members in {"EPL": ["EPL"], "CHAMP": ["CHAMP"], "SPL": ["SPL"],
                         "UCL": ["EPL", "ESP", "GER", "SPL", "UCL"]}.items():
        m = last_results[last_results["league"].isin(members)].copy()
        f = future[future["league"].isin(["UCL"] if key == "UCL" else members)].copy()
        if key == "UCL":
            m["xg_real"] = m[HXG].notna()
            m[HXG], m[AXG] = m[HXG].fillna(m[HG]), m[AXG].fillna(m[AG])
            m[HNPXG], m[ANPXG] = np.nan, np.nan
        spec = LEAGUES[key]
        m = _finalise_matches(m)
        f = f.assign(league=key)
        for c in FIXTURE_COLUMNS:
            if c not in f.columns:
                f[c] = np.nan
        f = f.sort_values(DATE).reset_index(drop=True)[FIXTURE_COLUMNS]
        used = set(m[HOME]) | set(m[AWAY])
        sd = seeds[seeds["team"].isin(used)]
        report = BuildReport(key, mode="sample")
        report.warnings.append("Synthetic sample data: invented teams and results for offline testing.")
        save_league(out_dir, key, m, f, sd, _meta(spec, m, f, sd, report, None))
    log.info("Sample data written to %s", out_dir)


def _round_robin(teams: List[str], rng: np.random.Generator) -> List[List[Tuple[str, str]]]:
    from engine.model import _double_round_robin
    return _double_round_robin(teams, rng)


# ======================================================================================
# CLI
# ======================================================================================

def _status() -> None:
    for key, spec in LEAGUES.items():
        for folder, mode in ((PROCESSED_DIR, "live"), (SAMPLE_DIR, "sample")):
            meta_path = folder / f"{key}_meta.json"
            if meta_path.exists():
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                print(f"{key:<6} {mode:<7} {m.get('n_matches', 0):>6} matches  last result {m.get('last_result')}  "
                      f"xG {100 * m.get('xg_coverage', 0):.0f}%  fixtures {m.get('n_fixtures', 0)}  "
                      f"Elo seeds {m.get('n_elo_seeds', 0)}  built {m.get('built_at')}")
                for w in m.get("warnings", [])[:5]:
                    print(f"         ! {w}")
                break
        else:
            print(f"{key:<6} no data yet")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Football data pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("update", help="fetch, cache and normalise data")
    up.add_argument("--leagues", nargs="+", default=list(LEAGUES), choices=list(LEAGUES))
    up.add_argument("--seasons", type=int, default=4, help="number of seasons including the current one")
    up.add_argument("--force", action="store_true", help="re-download even if the cache is fresh")
    up.add_argument("--offline", action="store_true", help="use cached files only")
    up.add_argument("--max-age-hours", type=float, default=6.0)
    sub.add_parser("status", help="show what data is available")
    sub.add_parser("sample", help="rebuild the synthetic sample data")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    if args.cmd == "status":
        _status()
    elif args.cmd == "sample":
        build_sample_data()
        _status()
    else:
        client = HttpClient(offline=args.offline, max_age_hours=args.max_age_hours, force=args.force)
        pipe = Pipeline(client, seasons=default_seasons(args.seasons))
        if not pipe.api_key:
            log.info("No FOOTBALL_DATA_API_KEY: Champions League uses openfootball (past seasons) and "
                     "domestic form; add a free key in .env for current-season UCL results and fixtures.")
        reports = pipe.run(args.leagues)
        print()
        for key, rep in reports.items():
            print(f"{key:<6} {rep.mode:<7} sources {rep.sources}")
            for w in rep.warnings[:6]:
                print(f"         ! {w}")
        _status()


if __name__ == "__main__":
    main()
