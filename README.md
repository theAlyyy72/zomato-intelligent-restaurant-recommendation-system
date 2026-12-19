# Zomato Intelligent Restaurant Recommendation System

An end-to-end machine learning project on Zomato restaurant data (Hyderabad):
restaurant clustering, review sentiment analysis, a content-based recommendation
engine, rating prediction, and a deployable web application.

## Project status

- [x] Phase 1: Repository skeleton and raw data
- [x] Phase 2: Data understanding and cleaning
- [x] Phase 3: EDA and hypothesis testing
- [x] Phase 4: Feature engineering and sentiment analysis (TF-IDF + Logistic Regression)
- [ ] Phase 4b: Restaurant clustering and segments
- [ ] Phase 5: Content-based recommendation engine
- [ ] Phase 6: Rating prediction
- [ ] Phase 7: FastAPI backend, Streamlit frontend, Docker, AWS

## Data

| File | Rows | Description |
|------|------|-------------|
| `data/raw/restaurants.csv` | 105 | Name, link, cost for two, collections, cuisines, timings |
| `data/raw/reviews.csv` | 10,000 | Restaurant, reviewer, review text, rating, reviewer metadata, time, pictures |
| `data/processed/cleaned_restaurants.csv` | 105 | Cleaned restaurant table |
| `data/processed/cleaned_reviews.csv` | 9,961 | Cleaned reviews with parsed metadata |
| `data/processed/review_sentiment.csv` | 9,954 | Out-of-fold sentiment predictions per review |
| `data/processed/restaurant_features.csv` | 105 | Restaurant-level feature table |

Raw files are never modified. Cleaned versions are written to `data/processed/`.

## Modelling approach

- **Sentiment:** TF-IDF (unigrams and bigrams) with Logistic Regression. Labels come from the star
  rating (1-2 negative, 2.5-3.5 neutral, 4-5 positive). Evaluation uses 5-fold cross-validation grouped by
  restaurant, so scores are measured on restaurants the model has not seen (macro F1 0.72).
- **Feature groups:** attribute features describe the restaurant; review features are computed from reviews
  and contain the rating, so they are never used to predict the rating (leakage).

## Known data issues (to be handled in cleaning)

- 5 restaurants have no reviews.
- `Rating` is stored as text and contains one non-numeric value (`Like`).
- `Cost` is stored as text with thousands separators (for example `1,300`).
- Some reviews have missing reviewer, text, or rating, and there are duplicate rows.
- There are no user-to-restaurant interaction histories and no coordinates, so the
  recommender is content-based and does not use distance.

## Repository layout

```
data/        raw and processed datasets
notebooks/   step-by-step analysis notebooks (01 to 07)
src/         reusable modules (data, features, recommendation, models, evaluation)
app/         frontend (Streamlit) and backend (FastAPI)
models/      saved model artifacts
tests/       unit tests
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Rebuild the cleaned datasets from the raw files:

```bash
python -m src.data.make_dataset
```

Run the unit tests:

```bash
python -m pytest tests
```

Notebooks are meant to be run in order (`01` to `07`) with the project virtual
environment selected as the Jupyter kernel.
