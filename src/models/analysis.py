"""
Follow-up analysis behind the README: how far can the model results be
trusted, and where does the signal come from?

    1. Test-season differences with 95% paired bootstrap intervals.
    2. Walk-forward check: the same comparison repeated over seven seasons,
       each predicted by models trained only on the seasons before it.
    3. Feature ablation for the logistic regression.
    4. Overfitting check: training vs validation log loss.
    5. Leakage demo: the same model on pre-match vs post-match Elo.
    6. Closing odds, a tougher version of the market benchmark.

Nothing here feeds back into model selection. Settings are the ones train.py
picked on 2024-25, so the walk-forward numbers for earlier seasons are a
stability check, not a second untouched test set (Elo's own settings were also
tuned on 2016-17 to 2023-24).

Usage:
    python -m src.models.analysis    # prints tables, writes docs/figures/*.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.clean_data import RAW_DIR
from src.features.build_features import FEATURE_COLUMNS
from src.models.evaluate import (
    bootstrap_diff_ci,
    encode_result,
    evaluate_probs,
    gap_closed,
    per_match_log_loss,
    predict_probs,
)
from src.models.train import (
    PROJECT_ROOT,
    TEST_SEASON,
    chronological_split,
    load_feature_table,
    majority_probs,
    make_model,
    market_probs,
)

FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"

# The settings train.py selects on the validation season.
CHOSEN_PARAMS = {
    "Logistic regression": {"C": 0.1},
    "Random forest": {"min_samples_leaf": 20, "max_depth": 6},
    "XGBoost": {"max_depth": 4, "n_estimators": 100},
}
ELO = ["home_elo", "away_elo"]
FORM = [c for c in FEATURE_COLUMNS if "form" in c]
REST = [c for c in FEATURE_COLUMNS if "rest" in c]
MIN_TRAIN_SEASONS = 3  # walk-forward starts once this many seasons are available


def fit_predict(name: str, train: pd.DataFrame, target: pd.DataFrame, features=FEATURE_COLUMNS) -> np.ndarray:
    """Fit a model family with its chosen settings on `train`, predict `target`."""
    model = make_model(name, **CHOSEN_PARAMS[name]).fit(train[features], encode_result(train["result"]))
    return predict_probs(model, target[features])


def all_predictions(train: pd.DataFrame, target: pd.DataFrame) -> dict[str, np.ndarray]:
    """Probabilities for `target` from both baselines, every model, and Elo alone."""
    return {
        "Baseline": majority_probs(train, target),
        "Market": market_probs(target),
        **{name: fit_predict(name, train, target) for name in CHOSEN_PARAMS},
        "Elo only": fit_predict("Logistic regression", train, target, ELO),
    }


def walk_forward(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """
    Predict each season from models trained on all earlier seasons.

    Returns per-season log loss, the pooled predictions, and pooled outcomes.
    """
    seasons = sorted(s for s in table["season"].unique() if s <= TEST_SEASON)  # complete seasons only
    rows, pooled, outcomes = {}, {}, []
    for i in range(MIN_TRAIN_SEASONS, len(seasons)):
        past, current = table[table["season"].isin(seasons[:i])], table[table["season"] == seasons[i]]
        y = encode_result(current["result"])
        predictions = all_predictions(past, current)
        rows[seasons[i]] = {name: evaluate_probs(p, y)["log_loss"] for name, p in predictions.items()}
        for name, p in predictions.items():
            pooled.setdefault(name, []).append(p)
        outcomes.append(y)
    return (
        pd.DataFrame(rows).T,
        {name: np.concatenate(parts) for name, parts in pooled.items()},
        np.concatenate(outcomes),
    )


def print_differences(predictions: dict[str, np.ndarray], y: np.ndarray) -> None:
    """Paired log-loss differences against logistic regression, with 95% intervals."""
    losses = {name: per_match_log_loss(p, y) for name, p in predictions.items()}
    for name in losses:
        if name != "Logistic regression":
            diff, low, high = bootstrap_diff_ci(losses["Logistic regression"], losses[name], n_boot=10_000)
            print(f"  logistic regression minus {name:<14} {diff:+.4f}  [{low:+.4f}, {high:+.4f}]")


def leak_elo(table: pd.DataFrame, k: float = 20.0, home_advantage: float = 60.0) -> pd.DataFrame:
    """Swap each pre-match rating for the post-match one: a deliberate leak."""
    expected = 1 / (1 + 10 ** ((table["away_elo"] - table["home_elo"] - home_advantage) / 400))
    change = k * (table["result"].map({"H": 1.0, "D": 0.5, "A": 0.0}) - expected)
    return table.assign(home_elo=table["home_elo"] + change, away_elo=table["away_elo"] - change)


def closing_odds_score(season_code: str) -> dict:
    """Score Bet365's closing odds (margin removed) on one raw season file."""
    raw = pd.read_csv(RAW_DIR / f"{season_code}_E0.csv", encoding="latin1")
    implied = 1 / raw[["B365CH", "B365CD", "B365CA"]].to_numpy(float)
    return evaluate_probs(implied / implied.sum(axis=1, keepdims=True), encode_result(raw["FTR"]))


def calibration(probs: np.ndarray, y: np.ndarray, width: float = 0.1, min_count: int = 50) -> pd.DataFrame:
    """Predicted probability vs how often it happened, over all three outcomes."""
    frame = pd.DataFrame({"predicted": probs.ravel(), "happened": np.eye(3)[y].ravel()})
    bins = pd.cut(frame["predicted"], np.arange(0, 1 + width, width))
    table = frame.groupby(bins, observed=True).agg(
        predicted=("predicted", "mean"), happened=("happened", "mean"), n=("happened", "size")
    )
    return table[table["n"] >= min_count]


# --- Figures ----------------------------------------------------------------
SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
MODEL_COLOR, MARKET_COLOR, BASELINE_COLOR = "#257de0", "#f47230", "#8c8c8c"


def _new_axes(size: tuple[float, float], title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=size, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[:].set_visible(False)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    fig.text(0.02, 0.965, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.965 - 0.32 / size[1], subtitle, fontsize=10, color=MUTED, va="top")
    return fig, ax


def plot_walk_forward(by_season: pd.DataFrame) -> None:
    fig, ax = _new_axes((9, 4.8), "The model tracks the market, but trails it every season",
                        "Log loss by season (lower is better). Each season is predicted from earlier seasons only.")
    x = range(len(by_season))
    for name, label, color in [("Baseline", "Baseline", BASELINE_COLOR),
                               ("Logistic regression", "Logistic\nregression", MODEL_COLOR),
                               ("Market", "Market", MARKET_COLOR)]:
        ax.plot(x, by_season[name], color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(label, (len(by_season) - 1, by_season[name].iloc[-1]), xytext=(11, 0),
                    textcoords="offset points", va="center", fontsize=10, color=INK)
    ax.set_xticks(list(x), by_season.index)
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=0.07, right=0.87, top=0.83, bottom=0.08)
    fig.savefig(FIGURE_DIR / "walk_forward.png", dpi=160)
    plt.close(fig)


def plot_calibration(model: pd.DataFrame, market: pd.DataFrame) -> None:
    fig, ax = _new_axes((6.4, 6.2), "The model is overconfident about strong favorites",
                        "Walk-forward predictions for all three outcomes, 2019-20 to 2025-26.")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate("perfect calibration", (0.9, 0.9), xytext=(-6, 8), textcoords="offset points",
                ha="right", fontsize=9, color=MUTED)
    for data, label, color in [(market, "Market", MARKET_COLOR), (model, "Logistic regression", MODEL_COLOR)]:
        ax.plot(data["predicted"], data["happened"], color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
    ticks = np.arange(0, 1.01, 0.2)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=ticks, yticks=ticks)
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.set_xlabel("Predicted probability", color=MUTED)
    ax.set_ylabel("How often it happened", color=MUTED)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.87, bottom=0.09)
    fig.savefig(FIGURE_DIR / "calibration.png", dpi=160)
    plt.close(fig)


def main() -> None:
    pd.set_option("display.width", 140, "display.max_columns", None)
    pd.set_option("display.float_format", "{:.4f}".format)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    table = load_feature_table()
    train, val, test = chronological_split(table)
    y_train, y_val, y_test = (encode_result(d["result"]) for d in (train, val, test))

    print("1. Test season (2025-26), 95% paired bootstrap intervals; negative = logistic regression better")
    print_differences(all_predictions(pd.concat([train, val]), test), y_test)

    by_season, pooled, y_pooled = walk_forward(table)
    print(f"\n2. Walk-forward log loss\n{by_season}")
    overall = pd.DataFrame({name: evaluate_probs(p, y_pooled) for name, p in pooled.items()}).T
    overall["gap_closed"] = [
        gap_closed(loss, overall.loc["Baseline", "log_loss"], overall.loc["Market", "log_loss"])
        for loss in overall["log_loss"]
    ]
    print(f"\nPooled over {len(y_pooled)} matches:\n{overall}")
    print_differences(pooled, y_pooled)

    print("\n3. Ablation: logistic regression on validation (2024-25)")
    subsets = {
        "All 11 features": FEATURE_COLUMNS, "Elo only": ELO, "Form only": FORM,
        "Head-to-head only": ["h2h_pts"], "Rest days only": REST,
        "Everything except Elo": [c for c in FEATURE_COLUMNS if c not in ELO],
    }
    ablation = {name: evaluate_probs(fit_predict("Logistic regression", train, val, cols), y_val)
                for name, cols in subsets.items()}
    print(pd.DataFrame(ablation).T[["accuracy", "log_loss"]])

    print("\n4. Training vs validation log loss")
    for name in CHOSEN_PARAMS:
        fit_loss = evaluate_probs(fit_predict(name, train, train), y_train)["log_loss"]
        val_loss = evaluate_probs(fit_predict(name, train, val), y_val)["log_loss"]
        print(f"  {name:<20} train {fit_loss:.4f}  validation {val_loss:.4f}")

    print("\n5. Leakage demo: logistic regression on validation")
    leaked = leak_elo(table)
    leaked_train, leaked_val, _ = chronological_split(leaked)
    for label, a, b in [("pre-match Elo", train, val), ("post-match Elo (leaked)", leaked_train, leaked_val)]:
        scores = evaluate_probs(fit_predict("Logistic regression", a, b), y_val)
        print(f"  {label:<24} accuracy {scores['accuracy']:.4f}  log loss {scores['log_loss']:.4f}")

    print("\n6. Bet365 closing odds")
    for season, code in [("2024-25", "2425"), ("2025-26", "2526")]:
        scores = closing_odds_score(code)
        print(f"  {season}  accuracy {scores['accuracy']:.4f}  log loss {scores['log_loss']:.4f}")

    model_calibration = calibration(pooled["Logistic regression"], y_pooled)
    market_calibration = calibration(pooled["Market"], y_pooled)
    print(f"\n7. Calibration (walk-forward)\nLogistic regression:\n{model_calibration}\nMarket:\n{market_calibration}")
    plot_walk_forward(by_season)
    plot_calibration(model_calibration, market_calibration)
    print(f"\nFigures written to {FIGURE_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
