"""
Evaluation utilities for comparing models against each other and against
the betting market.

Every model (baselines included) is scored on the same matches with:
    - accuracy: share of matches where the most likely outcome happened.
      Easy to explain, but it ignores how confident the prediction was.
    - log loss: scores the full probability distribution against what
      happened. This is the main metric, and the one that puts the model
      and the market's implied probabilities on equal footing.
    - a 3x3 confusion matrix (H/D/A), to spot models that never predict
      a draw, the usual failure mode for this problem.

All probability arrays here have one row per match and columns in LABELS
order (home win, draw, away win).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

# Fixed class order used everywhere: column 0 = home win, 1 = draw, 2 = away win.
# scikit-learn would otherwise sort the string labels alphabetically (A, D, H),
# which silently misaligns probabilities with the market's columns.
LABELS = ["H", "D", "A"]
LABEL_TO_INT = {label: i for i, label in enumerate(LABELS)}


def encode_result(result: pd.Series) -> np.ndarray:
    """Map 'H'/'D'/'A' results to 0/1/2 in LABELS order."""
    return result.map(LABEL_TO_INT).to_numpy()


def evaluate_probs(probs: np.ndarray, y: np.ndarray) -> dict:
    """
    Score predicted probabilities against encoded outcomes.

    Returns accuracy, log loss, and the share of matches where a draw was
    the top prediction (0 means the model never calls a draw).
    """
    # XGBoost returns float32 rows that can miss summing to 1 by ~1e-7, which
    # sklearn's log_loss warns about. Renormalizing in float64 is harmless.
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)
    picks = probs.argmax(axis=1)
    return {
        "accuracy": accuracy_score(y, picks),
        "log_loss": log_loss(y, probs, labels=list(range(len(LABELS)))),
        "draw_pick_rate": float((picks == LABEL_TO_INT["D"]).mean()),
    }


def evaluate_model(model, X: pd.DataFrame, y: np.ndarray) -> dict:
    """Score a fitted classifier whose classes are the encoded labels 0/1/2."""
    return evaluate_probs(predict_probs(model, X), y)


def predict_probs(model, X: pd.DataFrame) -> np.ndarray:
    """predict_proba with columns guaranteed to be in LABELS order."""
    probs = model.predict_proba(X)
    order = [list(model.classes_).index(i) for i in range(len(LABELS))]
    return probs[:, order]


def results_table(predictions: dict[str, np.ndarray], y: np.ndarray) -> pd.DataFrame:
    """
    One row per model, from a {name: probability array} dict, all scored on
    the same outcomes `y`. Sorted best (lowest log loss) first.
    """
    rows = [{"model": name, **evaluate_probs(probs, y)} for name, probs in predictions.items()]
    return pd.DataFrame(rows).set_index("model").sort_values("log_loss")


def confusion_table(probs: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """3x3 confusion matrix: rows = what happened, columns = top prediction."""
    matrix = confusion_matrix(y, np.asarray(probs).argmax(axis=1), labels=list(range(len(LABELS))))
    return pd.DataFrame(
        matrix,
        index=[f"actual {label}" for label in LABELS],
        columns=[f"pred {label}" for label in LABELS],
    )


def gap_closed(model_loss: float, floor_loss: float, market_loss: float) -> float:
    """
    Share of the log-loss gap between the majority-class baseline (floor)
    and the market that the model closes. 0 = no better than the floor,
    1 = as good as the market, above 1 = better than the market.
    """
    return (floor_loss - model_loss) / (floor_loss - market_loss)


def per_match_log_loss(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log loss of each match on its own (mean of this = log_loss)."""
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs / probs.sum(axis=1, keepdims=True), 1e-15, 1.0)
    return -np.log(probs[np.arange(len(y)), y])


def bootstrap_diff_ci(
    loss_a: np.ndarray, loss_b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """
    Mean of (loss_a - loss_b) per match, with a 95% paired bootstrap
    interval. Used to tell real differences from noise on small samples
    (one season is only 380 matches). An interval that contains 0 means
    the difference could easily be chance.
    """
    diff = np.asarray(loss_a) - np.asarray(loss_b)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)
