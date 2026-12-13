# Football Score Predictor

Dixon-Coles + xG + Elo prediction engine with a FastAPI backend and a dark Streamlit dashboard:
scoreline matrices, 1X2 / Over-Under / BTTS, fair odds, bookmaker margin removal, +EV detection
with fractional Kelly staking, same-game combos, and walk-forward backtesting.

## 0. Phone only (no computer): free hosting on Streamlit Cloud

`streamlit_app.py` is a one-program, phone-sized version. Put this folder in a GitHub
repository, sign in at https://share.streamlit.io with GitHub, choose **Create app**, pick the
repository, main file `streamlit_app.py`, and Deploy. Optional: in the app's **Settings > Secrets**
add `FOOTBALL_DATA_API_KEY = "your-key"`. In the app, tap **Get latest data** for each league.

## 1. Install and launch on a computer (5 minutes)

**Windows (PowerShell or Command Prompt)**
```bat
cd football-predictor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

**macOS / Linux**
```bash
cd football-predictor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

The dashboard opens at **http://localhost:8501** (API docs at http://127.0.0.1:8000/docs).
On first launch it runs on bundled **sample data** (invented teams), so everything works offline.
Python 3.10 or newer.

## 2. Load real data

```bash
cp .env.example .env                      # Windows: copy .env.example .env   (optional, see below)
python -m engine.data_pipeline update     # first run 3-5 minutes, then cached
python -m engine.data_pipeline status     # what you have
python run.py
```
You can also press **Update data** in the dashboard sidebar, then **Reload**.

| League | Results + odds | xG | Fixtures | Model |
|---|---|---|---|---|
| Premier League | football-data.co.uk | Understat (xG, npxG, deep) | Understat, openfootball, football-data.co.uk | Dixon-Coles + xG blend + Elo |
| Championship | football-data.co.uk | none | openfootball, football-data.co.uk | Dixon-Coles + Elo |
| Scottish Premiership | football-data.co.uk | none | football-data.co.uk | Dixon-Coles + Elo |
| Champions League | football-data.org (key) or openfootball (past seasons) | Understat for big-five clubs, goals elsewhere | football-data.org (key) | cross-league Dixon-Coles + hybrid xG + ClubElo-seeded Elo with Elo-informed priors |

**Optional free API key.** Register at https://www.football-data.org/client/register and put the key
in `.env` as `FOOTBALL_DATA_API_KEY=...`. Without it the Champions League model still works from
past seasons (openfootball, up to 2025-26) plus every club's current domestic form, but it has no
current-season European results or UCL fixtures (pick any two teams with *Custom matchup*).

**Rate limits and caching.** Every request goes through one client with a minimum gap per host
(football-data.org 6.5 s to stay under its 10 calls/minute free limit, Understat 3 s, others
1.5 s), retries with exponential backoff on 429/5xx (honouring `Retry-After` and
football-data.org's quota headers), and a disk cache in `data/raw/`. Finished seasons are
downloaded once; the current season refreshes after 6 hours (`--max-age-hours`). If a source is
down the last cached copy is used, and if there is none the app keeps the sample data.

## 3. Evaluate and tune

```bash
python -m engine.backtest --league all                         # walk-forward evaluation
python -m engine.backtest --league EPL --tune --train-stacker  # tune xi + xG blend, try the ML stacker
```
Each prediction is made only from data before the match. Reports log-loss, Brier and RPS for the
model, the **de-vigged bookmaker closing line** and a naive baseline, plus calibration, a value-bet
simulation with closing-line value, and the tuning grid. Results appear in the dashboard's
**Model health** tab; tuned settings and an adopted stacker are used automatically on the next launch.

## 4. Run the pieces separately

```bash
python -m uvicorn api.app:app --port 8000     # API
streamlit run ui/dashboard.py                 # dashboard (expects the API on port 8000)
pytest -q                                     # 60 tests
python -m engine.model                        # engine demo on a simulated league
```

## Layout

```
football-predictor/
├── run.py                    launches API + dashboard
├── requirements.txt  .env.example  pytest.ini  README.md
├── .streamlit/config.toml    dark theme
├── engine/
│   ├── model.py              Dixon-Coles MLE, xG model, Elo, GLM stacker, markets, Kelly
│   ├── data_pipeline.py      sources, rate-limited cache, name matching, league builders, sample data
│   ├── features.py           leakage-free rolling xG / goals / rest-day features, form series
│   └── backtest.py           walk-forward evaluation, tuning, stacker training
├── api/  app.py  schemas.py  FastAPI endpoints + Pydantic models
├── ui/   dashboard.py        Streamlit + Plotly
├── data/ raw/ processed/ sample/ team_aliases.csv
├── saved_models/             backtest results, tuned configs, stacker
└── tests/                    model, pipeline (offline payloads), features, backtest, API
```

## Troubleshooting

- **A team name didn't match across sources** (the `status` output and the league's
  `data/processed/<LEAGUE>_meta.json` list these): add a row to `data/team_aliases.csv`,
  e.g. `Nottingham Forest,Nott'm Forest`, then run `update` again.
- **"No matches in the model window"** in a prediction: that team has no recent data (promoted
  side, or a European club from a league not downloaded); it uses its Elo-based or promoted-team prior.
- **Understat or another site changes format**: that league falls back to goals only and a
  warning appears in `status`; nothing else breaks.
- **Sample data banner won't go away**: `python -m engine.data_pipeline status` shows which
  leagues failed to build and why.

Probabilities are model estimates, not guarantees. Bet only what you can afford to lose.
