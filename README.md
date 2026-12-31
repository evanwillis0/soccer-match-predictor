# Soccer Match Outcome Predictor

**[Try the live demo](https://evanwillis0.github.io/soccer-match-predictor/)**: pick two
teams from the current season for a prediction, or go through past forecasts match by
match against the bookmaker.

Predicts English Premier League results (home win, draw or away win) from past
results alone, and measures the predictions against bookmaker odds.

**Headline result:** on 2,660 matches across seven seasons, each predicted using
only earlier seasons, the model covers **77% of the distance between a
no-information baseline and the betting market**. It never beats the market in
any season. Almost all of its skill comes from an Elo rating system written from
scratch for this project.

![Log loss by season for the baseline, the model and the market](docs/figures/walk_forward.png)

**Contents:** [Results](#results) · [What I learned](#what-i-learned) ·
[How it works](#how-it-works) · [Demo and API](#demo-and-api) ·
[Design decisions](#design-decisions) ·
[Limitations](#limitations-and-next-steps) · [Run it](#run-it)

## Why this project

Match prediction is a well-studied problem with an unusually good benchmark:
bookmakers publish a professional forecast for every game. That makes it hard to
fool yourself. Beating "always pick the home team" is easy, so the useful
question is how close a model built only on public results can get to the market,
and what explains the rest.

## Results

### Final test: 2025-26

Models were trained on 2016-17 to 2023-24 and tuned on 2024-25, then refit on
both and scored on 2025-26 (380 matches). No feature, setting or model was chosen
using that season.

| Model | Accuracy | Log loss | Gap closed |
|---|---|---|---|
| Baseline (historical outcome rates) | 42.6% | 1.0851 | 0% |
| XGBoost | 48.9% | 1.0585 | 40% |
| **Logistic regression (selected)** | **48.4%** | **1.0384** | **70%** |
| Random forest | 47.4% | 1.0377 | 71% |
| Market (Bet365 odds) | 48.9% | 1.0185 | 100% |

**Log loss** is the main metric (lower is better). It scores the whole probability
forecast and punishes confident mistakes, while accuracy only looks at the top
pick. **Gap closed** is how far a model gets from the baseline's log loss to the
market's.

Logistic regression was selected because it had the best log loss on the validation
season. The random forest finished level with it here, but choosing a model by its test
score would make that score meaningless, so the selection stands.

### Is that difference real?

One season is a small sample, so each comparison has a 95% interval from a paired
bootstrap over matches. Negative means logistic regression is better.

| Logistic regression vs | 2025-26 (380 matches) | Walk-forward (2,660 matches) |
|---|---|---|
| Baseline | −0.047 (−0.087 to −0.005) | −0.079 (−0.095 to −0.061) |
| Market | +0.020 (−0.001 to +0.041) | +0.024 (+0.016 to +0.032) |
| Random forest | +0.001 (−0.016 to +0.017) | −0.006 (−0.013 to +0.002) |
| XGBoost | −0.020 (−0.038 to −0.002) | −0.019 (−0.027 to −0.010) |

The test season alone can't separate the model from the market. The walk-forward
check can: it repeats the experiment for every season from 2019-20 on, always
training on earlier seasons only, and there the market is clearly better. It also
shows logistic regression clearly beating XGBoost, but not random forest.

### This season: 2026-27 so far

For live predictions, the selected model is refit with 2025-26 added to its training
data, using the same settings. That makes 2025-26 useless as a test of the live model,
so its only fair test is 2026-27. After 170 matches (to 27 December 2026):

| Model | Accuracy | Log loss |
|---|---|---|
| Baseline | 42.4% | 1.0915 |
| **Live model** | **46.5%** | **1.0356** |
| Market (Bet365 odds) | 48.2% | 1.0307 |

These forecasts were computed after the matches, but each uses only results from before
kickoff. The 0.005 gap to the market has a 95% interval of −0.022 to +0.033, so half a
season can't show whether the model is catching up.

## What I learned

**1. Elo does nearly all the work.** The same logistic regression given only the
two Elo ratings matches the full 11-feature model.

| Features (validation, 2024-25) | Accuracy | Log loss |
|---|---|---|
| All 11 features | 51.8% | 0.983 |
| Elo only | 53.9% | 0.983 |
| Everything except Elo | 50.5% | 1.020 |
| Head-to-head only | 48.7% | 1.038 |
| Form only | 49.2% | 1.039 |
| Rest days only | 40.8% | 1.082 |

Across the seven walk-forward seasons, Elo alone is slightly ahead (0.988 vs
0.992, with an interval that just includes zero). Form and head-to-head do carry
signal by themselves, but it is signal Elo already has.

**2. More flexible models overfit.** The tree models fit the training seasons far
better and the next season worse. With about 3,000 matches and noisy outcomes, the
extra flexibility didn't pay off: over the walk-forward seasons, logistic regression
clearly beat XGBoost and was level with the random forest.

| Model | Training log loss | Validation log loss |
|---|---|---|
| Logistic regression | 0.957 | 0.983 |
| Random forest | 0.911 | 0.996 |
| XGBoost | 0.849 | 0.989 |

**3. The model is overconfident about strong favorites.** When it says about 75%,
the outcome happens 69% of the time; at 84%, it's 77%. The market is closer to
the diagonal in every bin. This is a specific, fixable weakness, and recalibration
is the first modeling step I'd try next.

<img src="docs/figures/calibration.png" width="480" alt="Calibration of the model and the market against actual outcome rates">

**4. Draws are almost never the most likely result.** On the test season, neither
the selected model nor the market made a draw its top pick once, even though 27%
of those matches were drawn. That isn't a bug: a draw is rarely the single most
likely outcome. The draw forecast still counts in log loss, where the model gave
draws 23% on average and the market 24%.

**5. The model depends on home advantage staying normal.** Its worst season was
2020-21, when it closed only 25% of the gap. Matches were played largely without
crowds, and away wins (40%) outnumbered home wins (38%) for the only time in the
data. The market adapted much better than a model trained on earlier seasons.

**6. My head-to-head hypothesis was wrong.** I expected past meetings to matter
most between evenly matched teams. I trained each model with and without
`h2h_pts` and compared validation log loss (negative means the feature helped).
"Close" means an Elo gap under 105, the training-set median.

| Model | Close matches (169) | Lopsided matches (211) |
|---|---|---|
| Logistic regression | +0.003 (−0.002 to +0.007) | −0.001 (−0.003 to +0.002) |
| Random forest | −0.002 (−0.008 to +0.004) | −0.000 (−0.006 to +0.006) |
| XGBoost | +0.003 (−0.010 to +0.015) | −0.003 (−0.013 to +0.006) |

Every interval includes zero. The likely reason is that recent meetings mostly
repeat what Elo already knows, and five games are too few to add more. This is one
season, so it's a lack of evidence rather than proof of no effect.

## How it works

```mermaid
flowchart LR
    A[Raw season CSVs] --> B[Clean match table]
    B --> C[Pre-match features<br/>Elo, form, rest, head-to-head]
    B --> D[Bookmaker odds<br/>margin removed]
    C --> E[Train 2016-17 to 2023-24]
    E --> F[Tune and select on 2024-25]
    F --> G[Test on 2025-26]
    D -->|benchmark only| G
    G --> H[Refit with 2025-26<br/>for the demo and API]
```

### Data

Match results and Bet365 odds come from
[football-data.co.uk](https://www.football-data.co.uk): 10 modeled seasons
(2016-17 to 2025-26, 3,800 matches), plus 2015-16 as a warm-up and 2026-27 so far for
live predictions. Checks in the EDA
notebook found no missing values or duplicates, 380 matches and 20 teams in every
season, and results that agree with the goals in every row.

### Features

Every feature uses only what was known before kickoff.

| Feature | Columns | What it is |
|---|---|---|
| Elo rating | `home_elo`, `away_elo` | Team strength before the match, from a custom Elo system |
| Rolling form | `home/away_form_pts`, `_goals_for`, `_goals_against` | Per-game averages over each team's last 5 matches |
| Head-to-head | `h2h_pts` | Home team's average points in the last 5 meetings, shrunk toward the league average |
| Rest days | `home/away_rest_days` | Days since each team's last league match, capped at 14 |

The odds are kept out of the features on purpose. A model that is fed the market's
own forecast can't tell you how close it gets to that forecast independently.

### Elo in brief

Each team has a rating. Before a match, the ratings give the home team an expected
score between 0 and 1:

```
expected = 1 / (1 + 10 ^ ((away − (home + 60)) / 400))
```

Afterwards both ratings move by `20 × (actual − expected)`, where a win counts as
1, a draw as 0.5 and a loss as 0. Beating a stronger team moves a rating more than
beating a weaker one.

## Demo and API

[![The demo site predicting Newcastle against Arsenal, each side shown in its kit colors](docs/figures/demo.png)](https://evanwillis0.github.io/soccer-match-predictor/)

**The [demo site](https://evanwillis0.github.io/soccer-match-predictor/) is static.**
There are only 380 possible pairings of 20 teams, so `src/models/export_site.py`
predicts them all ahead of time and the page looks them up. It loads immediately,
costs nothing to host and can't go down with a server. Predictions use the live model
and each team's rating and form after its latest match in the data. The 2025-26 history
uses the older model that was tested on that season, so no forecast shown comes from a
model that had already seen the result.

**The API** (`app/api.py`, FastAPI) computes predictions on request and runs locally:

```bash
uvicorn app.api:app --reload        # interactive docs at http://127.0.0.1:8000/docs
curl "http://127.0.0.1:8000/predict?home_team=Arsenal&away_team=Chelsea&date=2026-01-10"
```

With a `date`, it uses only matches played before that day. The model isn't
retrained, so dates before 2026-27 fall inside its training data.

**Both reuse the training features.** A fixture is added to the match table as a
placeholder row and run through the same `build_feature_table()` used in training.
Tests check that a past match gets exactly the features it had in the training table,
that changing later results can't change a prediction, and that the site's data still
matches the models.

## Design decisions

### Evaluation

- **Split by season, never randomly.** Elo and form carry information forward in
  time, so a random split would train on matches played after the ones being
  predicted.
- **The market is the benchmark.** Bookmaker odds include a margin (about 3% in
  the early seasons, 5.4% since 2019-20), so implied probabilities are normalized
  match by match to sum to 1.
- **Small settings grids.** Four settings for logistic regression, eight for random
  forest and nine for XGBoost, all scored on 2024-25. A larger search over 380
  validation matches would mostly be fitting noise.

### Preventing leakage

Leakage is the easiest way to get impressive, meaningless results here, so I
measured what it looks like. This is the same model on the validation season, with
correct pre-match ratings and then with ratings taken just after the match:

| Elo used | Accuracy | Log loss |
|---|---|---|
| Pre-match (correct) | 51.8% | 0.983 |
| Post-match (leaked) | 57.4% | 0.929 |

The leaked version looks like a good model rather than a broken one, and it would
appear to beat the market (0.971). Nothing about the score gives it away, so the
protection has to be in the code:

- Each match's features are recorded before its result updates any rating or
  history, and tests check that the current match is excluded.
- Same-match stats such as shots and corners never reach the model.
- Fill-in values, such as the league-average 1.39 points per game, are computed on
  the training seasons only.

### Elo ratings

- **Settings were tuned, not guessed.** A search over 252 combinations of update
  speed (K), home advantage and summer regression, scored by Brier score on the
  training seasons, chose K=20, home advantage 60 and no regression. That scored
  0.1554, against 0.1570 for my starting guesses and 0.1892 for a constant
  prediction. The top is flat, so the exact values matter little.
- **Ratings carry over fully between seasons.** I expected ratings to need pulling
  toward average each summer, because squads and managers change. The data
  disagreed: error rose steadily as the pull got stronger. Strong clubs mostly
  stay strong.
- **Promoted teams inherit the average rating of the relegated teams.** Promoted
  sides averaged 0.93 points per game in the training seasons, against 1.39 for the
  league, and 12 of 24 went straight back down. Starting them at 1500 would call
  them average. This rule also keeps the league's mean rating constant.
- **A draw counts as half a win.** An underdog that draws still gains rating and
  the favorite loses some. Elo's job is to measure strength; turning strength into
  a draw probability is left to the classifier.

### Form and head-to-head

- **A warm-up season.** 2015-16 builds ratings and history but is never modeled.
  Otherwise every team would start 2016-17 identical, with no form.
- **Promoted teams are kept, not dropped.** They have no recent top-flight form, so
  their first matches use typical promoted-team values (0.93 points, 1.00 scored,
  1.74 conceded). Dropping those rows would mean never training on a case the model
  meets every August.
- **Thin head-to-head records are shrunk.** The formula is
  `(points + 1.39 × 2) / (meetings + 2)`, as if every pair had two extra average
  meetings. One surprise win shouldn't look like dominance.
- **Meetings at either ground count.** That roughly doubles a very small sample.

## Limitations and next steps

**Limitations**

- **The benchmark isn't the market at its sharpest.** These are pre-closing odds,
  collected on Friday or Tuesday afternoons, because this source only has Bet365
  closing odds from 2019-20. On the test season, Bet365's closing odds score 1.013 against 1.0185
  here, so the true gap is a little wider.
- **The model only sees past league results.** It knows nothing about injuries,
  lineups, transfers, or cup and European matches, so rest days miss midweek games
  outside the league.
- **Walk-forward scores are slightly optimistic.** Elo and model settings were
  chosen on seasons that overlap that window. It is a stability check, and 2025-26
  is the only season kept out of every choice.
- **The exploratory notebook covers all seasons**, including the test season. It
  informed the general approach, not any setting.

**Next steps**

1. Recalibrate the probabilities to fix the overconfidence on favorites.
2. Compare the Elo-only model with the full one on 2026-27, which no decision has
   touched. If it holds up, ship the simpler model.
3. Add rolling shots and shots on target. They are already in the data and may say
   more about performance than goals do.

## Run it

The raw CSVs are in the repo, so nothing needs downloading. Developed on Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data.clean_data        # build data/processed/matches.csv
python -m src.models.train           # tune, compare, test, save the best model
python -m src.models.analysis        # intervals, walk-forward, ablation, figures
python -m src.models.export_site     # refresh the demo site's data
python -m pytest                     # 39 tests
```

To bring the predictions up to date during the season:

```bash
python -m src.data.download_data --seasons 2627 --refresh
python -m src.data.clean_data
python -m src.models.export_site
```

This updates ratings, form and the season's record. The model itself isn't retrained
mid-season.

`train` and `analysis` run in under a minute and print the results tables above. The
Elo search is in `notebooks/02_elo_tuning.ipynb`.

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

```
├── data/raw/                  season CSVs from football-data.co.uk
├── app/api.py                 prediction API
├── docs/                      demo site (GitHub Pages) and README figures
├── notebooks/
│   ├── 01_eda.ipynb           outcome rates, home advantage, market calibration
│   └── 02_elo_tuning.ipynb    grid search for the Elo settings
├── src/
│   ├── data/                  download and clean
│   ├── features/              Elo, form, rest, head-to-head, market probabilities
│   └── models/
│       ├── train.py           splits, baselines, tuning, final test
│       ├── evaluate.py        metrics, bootstrap intervals
│       ├── analysis.py        walk-forward, ablation, leakage demo, figures
│       ├── predict.py         one fixture, as of a given date
│       └── export_site.py     predictions for the demo site
└── tests/                     leakage, feature math, metrics, API and site data
```
