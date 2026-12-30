"""
Tests for single-match predictions, the API and the demo site's data.

These use the real match table, rebuilt from the CSVs in data/raw/, because the
main claim is that a one-off prediction sees exactly the same features as the
training table did.
"""

import json

import pytest
from fastapi.testclient import TestClient

from app import api
from src.data.clean_data import build_matches_table
from src.features.build_features import FEATURE_COLUMNS, build_feature_table
from src.models.evaluate import encode_result, predict_probs
from src.models.export_site import SITE_DATA_PATH
from src.models.predict import fixture_features, predict_match, season_on
from src.models.train import TEST_SEASON, TRAIN_SEASONS, VAL_SEASON, make_model


@pytest.fixture(scope="module")
def matches():
    return build_matches_table()


@pytest.fixture(scope="module")
def table(matches):
    return build_feature_table(matches)


@pytest.fixture(scope="module")
def bundle(table):
    """The model train.py selects and saves, refit here so tests need no .pkl file."""
    seasons = [*TRAIN_SEASONS, VAL_SEASON]
    rows = table[table["season"].isin(seasons)]
    model = make_model("Logistic regression", C=0.1).fit(rows[FEATURE_COLUMNS], encode_result(rows["result"]))
    return {"model": model, "features": FEATURE_COLUMNS, "trained_on": seasons}


@pytest.fixture
def client(matches, bundle, monkeypatch):
    monkeypatch.setattr(api, "resources", lambda: (matches, bundle))
    return TestClient(api.app)


def test_past_fixture_gets_the_same_features_as_the_training_table(matches, table):
    test_season = table[table["season"] == TEST_SEASON]
    # Opening day (promoted teams have no form yet), then a spread of the season.
    for _, row in test_season.iloc[[0, 1, 2, 3, 4, 5, 60, 150, 240, 330, 379]].iterrows():
        got = fixture_features(matches, row["home_team"], row["away_team"], row["date"]).iloc[0]
        assert got[FEATURE_COLUMNS].tolist() == pytest.approx(row[FEATURE_COLUMNS].tolist())


def test_later_results_cannot_change_a_prediction(matches, bundle):
    date = "2026-01-10"
    before = predict_match(matches, bundle, "Arsenal", "Chelsea", date)
    rewritten = matches.copy()
    later = rewritten["date"] >= date
    rewritten.loc[later, ["home_goals", "away_goals", "result"]] = [0, 9, "A"]
    assert predict_match(rewritten, bundle, "Arsenal", "Chelsea", date) == before


def test_season_on_uses_the_next_match(matches):
    assert season_on(matches, matches["date"].min()) == "2015-16"
    assert season_on(matches, "2025-07-01") == "2025-26"  # summer: the season about to start
    assert season_on(matches, "2030-01-01") == "2025-26"  # past the data: the last season


def test_api_predicts_and_probabilities_sum_to_one(client):
    response = client.get("/predict", params={"home_team": "Arsenal", "away_team": "Chelsea"})
    assert response.status_code == 200
    body = response.json()
    assert body["home_win"] + body["draw"] + body["away_win"] == pytest.approx(1)
    assert set(body["features"]) == set(FEATURE_COLUMNS)


@pytest.mark.parametrize("params", [
    {"home_team": "Arsenal", "away_team": "Arsenal"},
    {"home_team": "Arsenal", "away_team": "Leicester"},                      # relegated in 2025
    {"home_team": "Arsenal", "away_team": "Chelsea", "date": "2015-10-01"},  # warm-up season
    {"home_team": "Arsenal", "away_team": "Chelsea", "date": "soon"},
])
def test_api_rejects_bad_fixtures(client, params):
    assert client.get("/predict", params=params).status_code == 422


def test_api_lists_teams_for_a_date(client):
    assert len(client.get("/teams").json()["teams"]) == 20
    assert "Leicester" in client.get("/teams", params={"date": "2025-01-01"}).json()["teams"]


def test_site_data_is_up_to_date_with_the_model(matches, table, bundle):
    site = json.loads(SITE_DATA_PATH.read_text())
    test_season = table[table["season"] == TEST_SEASON]
    probs = predict_probs(bundle["model"], test_season[FEATURE_COLUMNS])
    assert len(site["replay"]) == 380
    for match, (_, row), expected in zip(site["replay"], test_season.iterrows(), probs):
        assert (match["home"], match["away"]) == (row["home_team"], row["away_team"])
        assert match["model"] == pytest.approx(expected, abs=2e-3)

    live = predict_match(matches, bundle, "Arsenal", "Chelsea")
    assert site["matchups"]["Arsenal"]["Chelsea"] == pytest.approx(
        [live["home_win"], live["draw"], live["away_win"]], abs=2e-3)
