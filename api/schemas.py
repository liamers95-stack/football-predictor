"""Pydantic request/response models for the FastAPI backend."""
from __future__ import annotations

from datetime import date
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class StakeSettings(BaseModel):
    bankroll: float = Field(100.0, gt=0, description="Bankroll in your currency units")
    kelly_multiplier: Optional[float] = Field(None, gt=0, le=1, description="0.25 = quarter Kelly")
    max_stake_fraction: Optional[float] = Field(None, gt=0, le=1, description="Cap per bet as a share of bankroll")
    min_edge: Optional[float] = Field(None, description="Minimum EV per unit to flag a bet (0.02 = 2%)")
    margin_method: Optional[Literal["shin", "power", "proportional"]] = None
    commission: Optional[float] = Field(None, ge=0, lt=1, description="Exchange commission on net winnings")


class PredictRequest(StakeSettings):
    league: str = Field("EPL", examples=["EPL"])
    home_team: str = Field(..., examples=["Arsenal"])
    away_team: str = Field(..., examples=["Chelsea"])
    match_date: Optional[date] = None
    neutral: bool = False
    book_odds: Dict[str, float] = Field(
        default_factory=dict,
        description="Decimal odds by selection: home, draw, away, over_2.5, under_2.5, btts_yes, "
                    "btts_no, dnb_home, 1X, cs_2-1, or a combo such as 'home & btts_yes'")
    use_stacker: bool = True


class ValueRequest(StakeSettings):
    probabilities: Dict[str, float] = Field(..., description="Model probability per selection")
    book_odds: Dict[str, float]


class ValueBetOut(BaseModel):
    selection: str
    model_prob: float
    fair_odds: Optional[float]
    book_odds: float
    market_prob: Optional[float]
    edge: float
    kelly_full: float
    stake_fraction: float
    stake: float
    is_value: bool


class MatrixOut(BaseModel):
    labels: List[str]
    rows: str
    columns: str
    probabilities: List[List[float]]


class ScoreOut(BaseModel):
    score: str
    probability: float


class PredictResponse(BaseModel):
    league: str
    data_mode: str
    home_team: str
    away_team: str
    match_date: Optional[str]
    neutral: bool
    expected_goals: Dict[str, Optional[float]]
    projected_xg: Dict[str, Optional[float]]
    rho: Optional[float]
    scoreline_matrix: MatrixOut
    probabilities: Dict[str, Optional[float]]
    fair_odds: Dict[str, Optional[float]]
    top_scorelines: List[ScoreOut]
    components: Dict[str, Optional[float]]
    value_bets: List[ValueBetOut]
    stacker_used: bool
    notes: List[str]


class LeagueStatus(BaseModel):
    key: str
    name: str
    data_mode: str
    n_matches: int
    n_continental: int
    first_date: Optional[str]
    last_result: Optional[str]
    xg_coverage: float
    xg_model: Optional[str]
    n_fixtures: int
    n_teams: int
    fitted_at: str
    fit_seconds: float
    config: Dict[str, object]
    stacker_active: bool
    backtest_available: bool
    warnings: List[str]
