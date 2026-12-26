# Zomato Intelligent Restaurant Recommendation System

An end-to-end machine learning project on Zomato restaurant data (Hyderabad):
restaurant clustering, review sentiment analysis, a content-based recommendation
engine, rating prediction, and a deployable web application.

## Project status

- [x] Phase 1: Repository skeleton and raw data
- [x] Phase 2: Data understanding and cleaning
- [x] Phase 3: EDA and hypothesis testing
- [x] Phase 4: Feature engineering and sentiment analysis (TF-IDF + Logistic Regression)
- [x] Phase 4b: Restaurant clustering and segments (K-Means, 3 segments)
- [x] Phase 5: Content-based recommendation engine
- [x] Phase 6: Rating prediction (restaurant rating from attributes, review rating from text)
- [x] Phase 7: FastAPI backend, Streamlit web application, Docker
- [ ] Phase 8: AWS deployment

## Data

| File | Rows | Description |
|------|------|-------------|
| `data/raw/restaurants.csv` | 105 | Name, link, cost for two, collections, cuisines, timings |
| `data/raw/reviews.csv` | 10,000 | Restaurant, reviewer, review text, rating, reviewer metadata, time, pictures |
| `data/processed/cleaned_restaurants.csv` | 105 | Cleaned restaurant table |
| `data/processed/cleaned_reviews.csv` | 9,961 | Cleaned reviews with parsed metadata |
| `data/processed/review_sentiment.csv` | 9,954 | Out-of-fold sentiment predictions per review |
| `data/processed/restaurant_features.csv` | 105 | Restaurant-level feature table |
| `data/processed/restaurant_clusters.csv` | 100 | Segment of each reviewed restaurant |

Raw files are never modified. Cleaned versions are written to `data/processed/`.

## Modelling approach

- **Sentiment:** TF-IDF (unigrams and bigrams) with Logistic Regression. Labels come from the star
  rating (1-2 negative, 2.5-3.5 neutral, 4-5 positive). Evaluation uses 5-fold cross-validation grouped by
  restaurant, so scores are measured on restaurants the model has not seen (macro F1 0.72).
- **Clustering:** K-Means with k = 3 on 7 standardised features (price, rating, review engagement, menu breadth,
  collections). Segments: Budget quick bites, Engaged mid-range spots, Featured top performers (silhouette 0.28,
  bootstrap stability 0.79). Notebook `08_clustering.ipynb` is an addition to the original structure.
- **Recommender:** content-based (the data has no user history and no coordinates). Similarity combines
  cuisine TF-IDF, price, shrunk rating and customer segment; preferences (cuisines, budget, minimum rating) are
  ranked with an explainable score. Offline proxy metrics beat random and "top rated" baselines
  (3x cuisine overlap of random, 95% price-consistent, 100% catalogue coverage).
- **Rating prediction:** (A) restaurant average rating from attribute features with Ridge regression,
  validated by repeated cross-validation and a 20-restaurant hold-out (attributes explain only a small part:
  RMSE 0.47 vs 0.52 baseline); (B) review star rating from text with TF-IDF + Ridge (RMSE 0.80 vs 1.48 baseline,
  R2 0.71, 81% within one star, validated on unseen restaurants). Review-based features are excluded from (A)
  because they leak the target (R2 0.94 with leakage vs 0.11 without).
- **Feature groups:** attribute features describe the restaurant; review features are computed from reviews
  and contain the rating, so they are never used to predict the rating (leakage).

## Web application

Two parts that talk over HTTP: a **FastAPI backend** (`app/backend`) and a **Streamlit frontend** (`app/frontend`).

```bash
# Terminal 1: the API (interactive documentation at http://localhost:8000/docs)
uvicorn app.backend.main:app --reload

# Terminal 2: the web application at http://localhost:8501 (reads the API address from API_URL)
streamlit run app/frontend/streamlit_app.py
```

On the first start the three small models used by the API are trained from `data/processed/` and saved to
`models/` (about 20 seconds); later starts load them. The same step can be run on its own with
`python -m src.models.train`.

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | status of the data and the models |
| `GET /cuisines`, `GET /segments` | catalogue information |
| `GET /restaurants` | search and filter (name, cuisine, rating, cost, segment), sort and page |
| `GET /restaurants/{name}` | details of one restaurant |
| `GET /restaurants/{name}/similar` | restaurants similar in cuisine, price, quality and segment |
| `POST /recommendations` | restaurants that match cuisines, budget and minimum rating |
| `POST /sentiment` | sentiment and estimated star rating of a review text |
| `POST /predict/restaurant-rating` | expected rating of a new restaurant from its attributes |

Example:

```bash
curl -X POST localhost:8000/recommendations -H "Content-Type: application/json" \
     -d '{"cuisines": ["biryani"], "budget_max": 800, "min_rating": 3.5, "top_n": 3}'
```

The web application has five pages: personalised recommendations, similar restaurants, a filterable catalogue
with the three segments, a review analyzer and an expected-rating estimate for a new restaurant.

### Docker

```bash
docker compose up --build
```

starts the API on http://localhost:8000 and the web application on http://localhost:8501. The image installs only
`requirements-app.txt`, trains the models while it is built and runs as a non-root user.

### Tests

```bash
python -m pytest
```

The suite covers the data and feature code, the models, the recommender, every API endpoint (including invalid
input) and the Streamlit pages (with a fake API).

## Known data issues (to be handled in cleaning)

- 5 restaurants have no reviews.
- `Rating` is stored as text and contains one non-numeric value (`Like`).
- `Cost` is stored as text with thousands separators (for example `1,300`).
- Some reviews have missing reviewer, text, or rating, and there are duplicate rows.
- There are no user-to-restaurant interaction histories and no coordinates, so the
  recommender is content-based and does not use distance.

## Official submission notebook

`notebooks/Zomato_Restaurant_Clustering_Final_Submission.ipynb` follows the course template section by section
(data understanding, wrangling, 19 charts with business answers, hypothesis tests, feature engineering and text
preprocessing, four models with tuning, explainability, saving and reloading the models). It is self-contained:
all helper functions are embedded, and the raw data is read from `data/raw/`, downloaded from this repository, or
uploaded in Google Colab. Run all cells from top to bottom.

## Repository layout

```
data/        raw and processed datasets
notebooks/   step-by-step analysis notebooks (01 to 08) and the final submission notebook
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

Run the tests:

```bash
python -m pytest
```

Notebooks are meant to be run in order (`01` to `08`) with the project virtual
environment selected as the Jupyter kernel.
