"""
Tests for src/models/ — the evaluation helpers and the chronological split.
Same pattern as test_features.py: tiny hand-made inputs with answers you can
check by hand.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.models import analysis
from src.models.analysis import leak_elo
from src.models.evaluate import (
    confusion_table,
    encode_result,
    evaluate_probs,
    gap_closed,
    predict_probs,
)
from src.models.train import chronological_split, market_probs


def test_encode_result_uses_home_draw_away_order():
    assert list(encode_result(pd.Series(["H", "D", "A", "H"]))) == [0, 1, 2, 0]


def test_predict_probs_reorders_columns_to_label_order():
    # A model whose classes_ come out in a different order (A, H, D) must
    # still give back columns in H, D, A order.
    class FakeModel:
        classes_ = np.array([2, 0, 1])

        def predict_proba(self, X):
            return np.array([[0.2, 0.5, 0.3]])  # A=0.2, H=0.5, D=0.3

    assert predict_probs(FakeModel(), None).tolist() == [[0.5, 0.3, 0.2]]


def test_evaluate_probs_perfect_and_uniform():
    y = np.array([0, 1, 2])
    perfect = evaluate_probs(np.eye(3), y)
    assert perfect["accuracy"] == 1.0
    assert perfect["log_loss"] == pytest.approx(0.0, abs=1e-9)

    # Equal odds on every outcome: log loss is ln(3) whatever happened.
    uniform = evaluate_probs(np.full((3, 3), 1 / 3), y)
    assert uniform["log_loss"] == pytest.approx(math.log(3))


def test_evaluate_probs_draw_pick_rate():
    probs = np.array([[0.2, 0.6, 0.2], [0.6, 0.2, 0.2]])
    assert evaluate_probs(probs, np.array([1, 0]))["draw_pick_rate"] == 0.5


def test_gap_closed():
    assert gap_closed(1.05, floor_loss=1.10, market_loss=1.00) == pytest.approx(0.5)
    assert gap_closed(1.00, floor_loss=1.10, market_loss=1.00) == pytest.approx(1.0)


def test_confusion_table_rows_are_actual_columns_are_predicted():
    probs = np.array([[0.6, 0.2, 0.2], [0.6, 0.2, 0.2], [0.1, 0.2, 0.7]])
    table = confusion_table(probs, np.array([0, 2, 2]))
    assert table.loc["actual H", "pred H"] == 1
    assert table.loc["actual A", "pred H"] == 1
    assert table.loc["actual A", "pred A"] == 1


def test_market_probs_column_order():
    df = pd.DataFrame({"prob_home": [0.5], "prob_draw": [0.3], "prob_away": [0.2]})
    assert market_probs(df).tolist() == [[0.5, 0.3, 0.2]]


def _season_table(rows):
    return pd.DataFrame(rows, columns=["season", "date"]).assign(date=lambda d: pd.to_datetime(d["date"]))


def test_chronological_split_by_season():
    table = _season_table([
        ("2022-23", "2022-08-06"), ("2023-24", "2023-08-12"),
        ("2024-25", "2024-08-16"), ("2025-26", "2025-08-15"),
    ])
    train, val, test = chronological_split(
        table, train_seasons=("2022-23", "2023-24"), val_season="2024-25", test_season="2025-26"
    )
    assert list(train["season"]) == ["2022-23", "2023-24"]
    assert list(val["season"]) == ["2024-25"]
    assert list(test["season"]) == ["2025-26"]


def test_chronological_split_rejects_overlapping_seasons():
    # Validation season placed BEFORE a training season: must refuse.
    table = _season_table([
        ("2024-25", "2024-08-16"), ("2023-24", "2023-08-12"), ("2025-26", "2025-08-15"),
    ])
    with pytest.raises(ValueError):
        chronological_split(
            table, train_seasons=("2024-25",), val_season="2023-24", test_season="2025-26"
        )


def test_leak_elo_moves_ratings_toward_the_result():
    # Equal effective ratings (away 60 higher cancels home advantage), so the
    # expected score is 0.5 and a home win shifts each rating by k / 2 = 10.
    table = pd.DataFrame({"home_elo": [1500.0], "away_elo": [1560.0], "result": ["H"]})
    leaked = leak_elo(table)
    assert leaked["home_elo"].iloc[0] == pytest.approx(1510.0)
    assert leaked["away_elo"].iloc[0] == pytest.approx(1550.0)


def test_walk_forward_only_trains_on_earlier_seasons(monkeypatch):
    seen = []

    def fake_predictions(past, current):
        seen.append((list(past["season"]), list(current["season"])))
        return {"Baseline": np.full((len(current), 3), 1 / 3)}

    monkeypatch.setattr(analysis, "all_predictions", fake_predictions)
    table = pd.DataFrame({"season": ["2019-20", "2016-17", "2018-19", "2017-18"], "result": list("HDAH")})
    by_season, pooled, y = analysis.walk_forward(table)
    assert [current for _, current in seen] == [["2019-20"]]
    assert sorted(seen[0][0]) == ["2016-17", "2017-18", "2018-19"]
    assert len(pooled["Baseline"]) == len(y) == 1
