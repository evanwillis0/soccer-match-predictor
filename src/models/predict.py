"""
Predict a single fixture as of a given date, with the live model.

The fixture is inserted into the match table as a placeholder row and run
through the same build_feature_table() used in training, so there is no
second copy of the feature logic to drift out of step. Every feature looks
backward only, so neither the placeholder's result nor any later match can
affect the row's own features.

Usage:
    python -m src.models.predict "Arsenal" "Chelsea"
    python -m src.models.predict "Arsenal" "Chelsea" 2026-01-10
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

from src.features.build_features import WARMUP_SEASONS, build_feature_table
from src.models.evaluate import predict_probs
from src.models.train import LIVE_MODEL_PATH, MATCHES_PATH

DEFAULT_DAYS_AHEAD = 7


def load_matches(path: Path = MATCHES_PATH) -> pd.DataFrame:
    """Read the processed match table (built by src.data.clean_data)."""
    return pd.read_csv(path, parse_dates=["date"])


def load_model(path: Path = LIVE_MODEL_PATH) -> dict:
    """Read the saved model bundle (written by src.models.train)."""
    return joblib.load(path)


def default_date(matches: pd.DataFrame) -> pd.Timestamp:
    """One week after the last match in the data."""
    return matches["date"].max() + pd.Timedelta(days=DEFAULT_DAYS_AHEAD)


def season_on(matches: pd.DataFrame, date: pd.Timestamp) -> str:
    """
    The season a fixture on `date` belongs to: that of the next match on or
    after it, so a summer date counts toward the season about to start. Past
    the end of the data, it's the last season available.
    """
    upcoming = matches[matches["date"] >= date]
    row = upcoming.loc[upcoming["date"].idxmin()] if len(upcoming) else matches.loc[matches["date"].idxmax()]
    return row["season"]


def teams_in_season(matches: pd.DataFrame, season: str) -> list[str]:
    """Alphabetical list of the teams that played in `season`."""
    rows = matches[matches["season"] == season]
    return sorted(set(rows["home_team"]) | set(rows["away_team"]))


def fixture_features(matches: pd.DataFrame, home: str, away: str, date: pd.Timestamp) -> pd.DataFrame:
    """
    One-row feature table for `home` v `away` on `date`, using only matches
    played before that day.

    Raises:
        ValueError: if the teams are the same or weren't in the league that
            season, or the date falls before the first modeled season.
    """
    date = pd.Timestamp(date).normalize()
    if home == away:
        raise ValueError("Pick two different teams")
    season = season_on(matches, date)
    if season in WARMUP_SEASONS:
        raise ValueError(f"{season} is only used to warm up the ratings; pick a later date")
    for team in (home, away):
        if team not in teams_in_season(matches, season):
            raise ValueError(f"{team!r} was not in the Premier League in {season}")

    # Drop anything else these two teams play that day (for a past date, that
    # includes the real match), so the fixture follows their previous game.
    same_day = (matches["date"] == date) & (
        matches["home_team"].isin([home, away]) | matches["away_team"].isin([home, away])
    )
    placeholder = pd.DataFrame([{
        "date": date, "season": season, "home_team": home, "away_team": away,
        "home_goals": 0, "away_goals": 0, "result": "D",
        "odds_home": 3.0, "odds_draw": 3.0, "odds_away": 3.0,
    }])
    table = build_feature_table(pd.concat([matches[~same_day], placeholder], ignore_index=True))
    return table[(table["date"] == date) & (table["home_team"] == home) & (table["away_team"] == away)]


def predict_match(matches: pd.DataFrame, bundle: dict, home: str, away: str, date=None) -> dict:
    """Win/draw/loss probabilities for one fixture, plus the features behind them."""
    date = default_date(matches) if date is None else pd.Timestamp(date).normalize()
    row = fixture_features(matches, home, away, date)
    probs = predict_probs(bundle["model"], row[bundle["features"]])[0]
    return {
        "home_team": home,
        "away_team": away,
        "date": date.date().isoformat(),
        "home_win": float(probs[0]),
        "draw": float(probs[1]),
        "away_win": float(probs[2]),
        "features": {name: float(row[name].iloc[0]) for name in bundle["features"]},
    }


def main() -> None:
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    try:
        p = predict_match(load_matches(), load_model(), *sys.argv[1:])
    except ValueError as error:
        raise SystemExit(f"Error: {error}")
    print(f"{p['home_team']} v {p['away_team']}, {p['date']}")
    print(f"  Home win {p['home_win']:.1%}   Draw {p['draw']:.1%}   Away win {p['away_win']:.1%}")


if __name__ == "__main__":
    main()
