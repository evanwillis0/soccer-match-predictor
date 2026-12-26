# Deployment (planned)

The FastAPI endpoint and Streamlit demo will live here. Nothing is built yet.

- `api.py`: a `/predict` endpoint that takes `home_team`, `away_team` and `date`
  and returns home win, draw and away win probabilities. It will load
  `models/best_model.pkl` and compute the match's features as of `date` with the
  same functions used in training (`src/features/build_features.py`).
- `streamlit_app.py`: two team dropdowns and a probability chart, with the
  bookmaker's odds alongside when they're available.
