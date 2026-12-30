"""
Prediction API.

    uvicorn app.api:app --reload      # then open http://127.0.0.1:8000/docs

Needs data/processed/matches.csv and models/best_model.pkl, which are built by
`python -m src.data.clean_data` and `python -m src.models.train`.
"""

from datetime import date as Date
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.models.predict import (
    default_date,
    load_matches,
    load_model,
    predict_match,
    season_on,
    teams_in_season,
)

app = FastAPI(
    title="Premier League match predictor",
    description="Home win, draw and away win probabilities from past results alone.",
)


class Prediction(BaseModel):
    home_team: str
    away_team: str
    date: Date
    home_win: float
    draw: float
    away_win: float
    features: dict[str, float]


@lru_cache(maxsize=1)
def resources():
    """Load the data and model once, on the first request."""
    try:
        return load_matches(), load_model()
    except FileNotFoundError as error:
        raise HTTPException(503, "Run src.data.clean_data and src.models.train first") from error


@app.get("/teams")
def teams(date: Date | None = None) -> dict:
    """Teams that can be predicted on `date` (default: just after the latest data)."""
    matches, _ = resources()
    season = season_on(matches, default_date(matches) if date is None else str(date))
    return {"season": season, "teams": teams_in_season(matches, season)}


@app.get("/predict")
def predict(home_team: str, away_team: str, date: Date | None = None) -> Prediction:
    """
    Predict one fixture using only matches played before `date`. The model
    itself is not retrained: it was fit on 2016-17 to 2024-25, so forecasts for
    dates inside those seasons are not out-of-sample.
    """
    matches, bundle = resources()
    try:
        return Prediction(**predict_match(matches, bundle, home_team, away_team, date))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
