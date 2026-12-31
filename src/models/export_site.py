"""
Precompute everything the demo site shows and write it to docs/data.json.

The site is static, so Python makes every prediction ahead of time with the
same code the API uses. That keeps all model logic in one language: the page
only looks numbers up.

Contents:
    matchups  every home/away pairing of the latest season's teams, one week
              after the last match in the data, from the live model
    seasons   past forecasts for two seasons, each from a model that never
              trained on that season: 2026-27 so far (live model) and 2025-26
              (the model tested in train.py). Each has a match list with the
              model's forecast, the bookmaker's and the real score, plus
              metrics for the model, the market and the baseline.

Usage (after src.models.train):
    python -m src.models.export_site
"""

import json

import numpy as np
import pandas as pd

from src.features.build_features import build_feature_table
from src.models.evaluate import encode_result, evaluate_probs, predict_probs
from src.models.predict import (
    default_date,
    load_matches,
    load_model,
    predict_match,
    season_on,
    teams_in_season,
)
from src.models.train import (
    LIVE_MODEL_PATH,
    MODEL_PATH,
    PROJECT_ROOT,
    TEST_SEASON,
    majority_probs,
    market_probs,
)

SITE_DATA_PATH = PROJECT_ROOT / "docs" / "data.json"


def rounded(values, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def build_matchups(matches: pd.DataFrame, bundle: dict) -> dict:
    """Predict every pairing, and collect each team's current rating and form."""
    date = default_date(matches)
    season = season_on(matches, date)
    names = teams_in_season(matches, season)
    teams, matchups = {}, {}
    for home in names:
        matchups[home] = {}
        for away in names:
            if home == away:
                continue
            p = predict_match(matches, bundle, home, away, date)
            f = p["features"]
            matchups[home][away] = rounded([p["home_win"], p["draw"], p["away_win"]])
            teams[home] = {
                "elo": round(f["home_elo"]),
                "form": rounded([f["home_form_pts"], f["home_form_goals_for"], f["home_form_goals_against"]], 2),
            }
    return {"season": season, "data_through": matches["date"].max().date().isoformat(),
            "teams": teams, "matchups": matchups}


def build_replay(matches: pd.DataFrame, table: pd.DataFrame, bundle: dict, season: str) -> dict:
    """Forecasts for one season, match by match, from a model that never trained on it."""
    if season in bundle["trained_on"]:
        raise ValueError(f"This model was trained on {season}, so it can't be replayed honestly")
    trained = table[table["season"].isin(bundle["trained_on"])]
    test = table[table["season"] == season]

    y = encode_result(test["result"])
    forecasts = {"model": predict_probs(bundle["model"], test[bundle["features"]]),
                 "market": market_probs(test),
                 "baseline": majority_probs(trained, test)}
    summary = {}
    for name, probs in forecasts.items():
        scores = evaluate_probs(probs, y)
        summary[name] = {"accuracy": round(float(scores["accuracy"]), 4),
                         "log_loss": round(float(scores["log_loss"]), 4),
                         "correct": int((np.argmax(probs, axis=1) == y).sum())}

    scores = matches[["date", "home_team", "away_team", "home_goals", "away_goals"]]
    rows = test[["date", "home_team", "away_team", "result"]].merge(
        scores, on=["date", "home_team", "away_team"], how="left", validate="one_to_one")
    replay = [
        {"date": r.date.date().isoformat(), "home": r.home_team, "away": r.away_team,
         "score": [int(r.home_goals), int(r.away_goals)], "result": r.result,
         "model": rounded(model), "market": rounded(market)}
        for r, model, market in zip(rows.itertuples(), forecasts["model"], forecasts["market"])
    ]
    return {"trained_through": bundle["trained_on"][-1], "summary": summary, "replay": replay}


def main() -> None:
    matches = load_matches()
    table = build_feature_table(matches)
    live, tested = load_model(LIVE_MODEL_PATH), load_model(MODEL_PATH)
    data = build_matchups(matches, live)
    data["seasons"] = {
        data["season"]: build_replay(matches, table, live, data["season"]),
        TEST_SEASON: build_replay(matches, table, tested, TEST_SEASON),
    }
    SITE_DATA_PATH.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"Wrote {SITE_DATA_PATH.relative_to(PROJECT_ROOT)} "
          f"({SITE_DATA_PATH.stat().st_size / 1024:.0f} KB, results to {data['data_through']})")
    for season, replay in data["seasons"].items():
        print(f"\n{season} ({len(replay['replay'])} matches)\n{pd.DataFrame(replay['summary']).T}")


if __name__ == "__main__":
    main()
