"""
Model training for the match outcome predictor.

Target: `result` (H/D/A), a 3-class classification problem.

Splits are chronological, never random:
    train      2016-17 to 2023-24 (8 seasons)
    validation 2024-25            (choose settings and the best model)
    test       2025-26            (scored once, at the very end)
A random split would let the model learn from matches played after the ones
it predicts, through the rolling form and Elo features.

Pipeline:
    1. Baselines: majority class (training-set outcome frequencies, so it
       always picks a home win) and the market (Bet365 implied probabilities).
    2. Models, in increasing complexity: multinomial logistic regression,
       random forest, XGBoost. Each gets a small settings grid, picked by
       validation log loss.
    3. Head-to-head experiment: each model with and without `h2h_pts`,
       broken down by Elo gap (see README "Hypotheses to test").
    4. Final test: the chosen settings are refit on train + validation and
       scored once on 2025-26. The best model by validation log loss is saved
       to models/best_model.pkl, so the test results can be reproduced.
    5. Live model: the same family and settings, refit with 2025-26 included,
       saved to models/live_model.pkl for predicting 2026-27. Nothing is chosen
       at this step, and its only fair test is matches from 2026-27 on.

Usage:
    python -m src.models.train
"""

from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features.build_features import FEATURE_COLUMNS, MARKET_COLUMNS, build_feature_table
from src.models.evaluate import (
    LABELS,
    bootstrap_diff_ci,
    confusion_table,
    encode_result,
    evaluate_probs,
    gap_closed,
    per_match_log_loss,
    predict_probs,
    results_table,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATCHES_PATH = PROJECT_ROOT / "data" / "processed" / "matches.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
LIVE_MODEL_PATH = PROJECT_ROOT / "models" / "live_model.pkl"

TRAIN_SEASONS = (
    "2016-17", "2017-18", "2018-19", "2019-20",
    "2020-21", "2021-22", "2022-23", "2023-24",
)
VAL_SEASON = "2024-25"
TEST_SEASON = "2025-26"

RANDOM_STATE = 42

# Small, deliberate grids: the dataset is ~3,000 training matches, so the
# goal is sensible regularization, not squeezing out the last 0.001.
PARAM_GRIDS = {
    "Logistic regression": {"C": [0.01, 0.1, 1.0, 10.0]},
    "Random forest": {"min_samples_leaf": [5, 20, 50, 100], "max_depth": [None, 6]},
    "XGBoost": {"max_depth": [2, 3, 4], "n_estimators": [100, 200, 400]},
}


def make_model(name: str, **params):
    """Build an unfitted model of the given family with the given settings."""
    if name == "Logistic regression":
        # Scaling matters here: Elo (~1500) and form (~1.4) are on very
        # different scales. The scaler is fit on training rows only, inside
        # the pipeline. lbfgs fits a single multinomial model for 3 classes.
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **params))
    if name == "Random forest":
        return RandomForestClassifier(
            n_estimators=500, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=-1, **params
        )
    if name == "XGBoost":
        return XGBClassifier(
            objective="multi:softprob", learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="mlogloss",
            random_state=RANDOM_STATE, n_jobs=-1, **params,
        )
    raise ValueError(f"Unknown model family: {name}")


def load_feature_table(path: Path = MATCHES_PATH) -> pd.DataFrame:
    """Read the processed matches and build the leak-free feature table."""
    matches = pd.read_csv(path, parse_dates=["date"])
    return build_feature_table(matches)


def chronological_split(
    table: pd.DataFrame,
    train_seasons: tuple[str, ...] = TRAIN_SEASONS,
    val_season: str = VAL_SEASON,
    test_season: str = TEST_SEASON,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by season into (train, validation, test). Raises if they overlap in time."""
    train = table[table["season"].isin(train_seasons)]
    val = table[table["season"] == val_season]
    test = table[table["season"] == test_season]
    if train["date"].max() >= val["date"].min() or val["date"].max() >= test["date"].min():
        raise ValueError("Splits are not strictly chronological")
    return train, val, test


def market_probs(df: pd.DataFrame) -> np.ndarray:
    """Market-implied probabilities as an array in LABELS order (H, D, A)."""
    return df[MARKET_COLUMNS].to_numpy()


def majority_probs(train: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Training-set outcome frequencies for every match: the 'no information' floor."""
    dummy = DummyClassifier(strategy="prior").fit(train[FEATURE_COLUMNS], encode_result(train["result"]))
    return predict_probs(dummy, df[FEATURE_COLUMNS])


def tune(name: str, train: pd.DataFrame, val: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Fit every setting in the family's grid on train, score on validation."""
    grid = PARAM_GRIDS[name]
    y_train, y_val = encode_result(train["result"]), encode_result(val["result"])
    rows = []
    for values in product(*grid.values()):
        params = dict(zip(grid.keys(), values))
        model = make_model(name, **params).fit(train[features], y_train)
        rows.append({"params": params, **evaluate_probs(predict_probs(model, val[features]), y_val)})
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def h2h_experiment(
    train: pd.DataFrame, val: pd.DataFrame, best_params: dict[str, dict]
) -> pd.DataFrame:
    """
    Train each model with and without `h2h_pts` and compare validation log
    loss on close vs lopsided matches.

    "Close" = absolute pre-match Elo gap below the TRAINING-set median gap,
    so the cutoff isn't chosen using validation data. A negative
    `h2h_gain` means log loss went down, i.e. h2h_pts helped.
    """
    without_h2h = [c for c in FEATURE_COLUMNS if c != "h2h_pts"]
    y_train, y_val = encode_result(train["result"]), encode_result(val["result"])

    cutoff = (train["home_elo"] - train["away_elo"]).abs().median()
    close = ((val["home_elo"] - val["away_elo"]).abs() < cutoff).to_numpy()

    rows = []
    for name, params in best_params.items():
        losses = {}
        for label, features in [("with", FEATURE_COLUMNS), ("without", without_h2h)]:
            model = make_model(name, **params).fit(train[features], y_train)
            losses[label] = per_match_log_loss(predict_probs(model, val[features]), y_val)
        for group, mask in [("close", close), ("lopsided", ~close), ("all", np.ones_like(close))]:
            gain, low, high = bootstrap_diff_ci(losses["with"][mask], losses["without"][mask])
            rows.append({
                "model": name, "matches": group, "n": int(mask.sum()),
                "log_loss_with": losses["with"][mask].mean(),
                "log_loss_without": losses["without"][mask].mean(),
                "h2h_gain": gain, "ci_low": low, "ci_high": high,
            })
    table = pd.DataFrame(rows)
    table.attrs["elo_gap_cutoff"] = cutoff
    return table


def logistic_coefficients(model) -> pd.DataFrame:
    """Standardized coefficients of the logistic regression, one column per outcome."""
    lr = model[-1]
    return pd.DataFrame(lr.coef_.T, index=FEATURE_COLUMNS, columns=[f"coef {LABELS[c]}" for c in lr.classes_])


def fit_bundle(table: pd.DataFrame, name: str, params: dict, seasons: list[str]) -> dict:
    """Fit one model on the given seasons and package it with what's needed to use it."""
    rows = table[table["season"].isin(seasons)]
    model = make_model(name, **params).fit(rows[FEATURE_COLUMNS], encode_result(rows["result"]))
    return {"model": model, "name": name, "params": params, "features": FEATURE_COLUMNS,
            "labels": LABELS, "trained_on": list(seasons)}


def main() -> None:
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", "{:.4f}".format)

    table = load_feature_table()
    train, val, test = chronological_split(table)
    print(f"Train {len(train)} matches ({TRAIN_SEASONS[0]} to {TRAIN_SEASONS[-1]}), "
          f"validation {len(val)} ({VAL_SEASON}), test {len(test)} ({TEST_SEASON})\n")

    # --- 1. Tune each model family on validation ---------------------------
    best_params = {}
    for name in PARAM_GRIDS:
        scores = tune(name, train, val, FEATURE_COLUMNS)
        best_params[name] = scores.loc[0, "params"]
        print(f"{name}: best settings {best_params[name]} "
              f"(validation log loss {scores.loc[0, 'log_loss']:.4f})")

    # --- 2. Validation results ---------------------------------------------
    y_train, y_val, y_test = (encode_result(d["result"]) for d in (train, val, test))
    val_preds = {"Majority class baseline": majority_probs(train, val),
                 "Market (bookmaker odds)": market_probs(val)}
    fitted = {}
    for name, params in best_params.items():
        fitted[name] = make_model(name, **params).fit(train[FEATURE_COLUMNS], y_train)
        val_preds[name] = predict_probs(fitted[name], val[FEATURE_COLUMNS])
    val_results = results_table(val_preds, y_val)
    print(f"\nValidation ({VAL_SEASON}):\n{val_results}")

    model_names = list(PARAM_GRIDS)
    best_name = val_results.loc[model_names, "log_loss"].idxmin()
    print(f"\nBest model on validation: {best_name}")
    print(f"\nLogistic regression coefficients (standardized features):\n"
          f"{logistic_coefficients(fitted['Logistic regression'])}")

    # --- 3. Head-to-head hypothesis ----------------------------------------
    h2h = h2h_experiment(train, val, best_params)
    print(f"\nHead-to-head experiment on {VAL_SEASON} "
          f"(close = Elo gap < {h2h.attrs['elo_gap_cutoff']:.0f}; negative gain = h2h helped):")
    print(h2h.to_string(index=False))

    # --- 4. Final test: refit on train + validation, score once -------------
    train_val = pd.concat([train, val])
    y_train_val = encode_result(train_val["result"])
    test_preds = {"Majority class baseline": majority_probs(train_val, test),
                  "Market (bookmaker odds)": market_probs(test)}
    final = {}
    for name, params in best_params.items():
        final[name] = make_model(name, **params).fit(train_val[FEATURE_COLUMNS], y_train_val)
        test_preds[name] = predict_probs(final[name], test[FEATURE_COLUMNS])
    test_results = results_table(test_preds, y_test)
    floor = test_results.loc["Majority class baseline", "log_loss"]
    market = test_results.loc["Market (bookmaker odds)", "log_loss"]
    test_results["gap_closed"] = [gap_closed(loss, floor, market) for loss in test_results["log_loss"]]
    print(f"\nTest ({TEST_SEASON}), models refit on train + validation:\n{test_results}")
    print(f"\nConfusion matrix, {best_name} on test:\n{confusion_table(test_preds[best_name], y_test)}")
    print(f"\nConfusion matrix, market on test:\n{confusion_table(test_preds['Market (bookmaker odds)'], y_test)}")

    # --- 5. Save the tested model, and refit it with the test season to go live
    MODEL_PATH.parent.mkdir(exist_ok=True)
    tested_seasons = [*TRAIN_SEASONS, VAL_SEASON]
    for path, seasons in [(MODEL_PATH, tested_seasons), (LIVE_MODEL_PATH, [*tested_seasons, TEST_SEASON])]:
        joblib.dump(fit_bundle(table, best_name, best_params[best_name], seasons), path)
        print(f"\nSaved {best_name} (trained on {seasons[0]} to {seasons[-1]}) to {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
