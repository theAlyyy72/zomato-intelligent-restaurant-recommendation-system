"""Review sentiment model: TF-IDF features with logistic regression.

Sentiment labels are derived from the star rating, so the model learns to
predict "how happy was this reviewer" from the review text alone.
"""
from __future__ import annotations

import inspect

import inspect

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.features.text import STOP_WORDS, TOKEN_PATTERN, clean_text

LABELS = ["negative", "neutral", "positive"]  # alphabetical, as sklearn orders classes
RANDOM_STATE = 42


def rating_to_sentiment(rating: pd.Series) -> pd.Series:
    """Map star ratings to sentiment labels: <= 2 negative, >= 4 positive, else neutral."""
    labels = np.select([rating <= 2, rating >= 4], ["negative", "positive"], default="neutral")
    return pd.Series(labels, index=rating.index, name="sentiment")


def make_logistic_regression(C: float = 1.0) -> LogisticRegression:
    """Logistic regression with regularisation strength C.

    scikit-learn 1.10 replaced the parameter C by alpha = 1 / C and warns when C is used,
    so the new name is used whenever the installed version supports it.
    """
    strength = (
        {"alpha": 1.0 / C}
        if "alpha" in inspect.signature(LogisticRegression).parameters
        else {"C": C}
    )
    return LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE, **strength
    )


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """TF-IDF on cleaned review text (unigrams and bigrams, negations kept)."""
    return TfidfVectorizer(
        preprocessor=clean_text,
        token_pattern=TOKEN_PATTERN,
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        min_df=3,
        max_features=50000,
        sublinear_tf=True,
    )


def _logistic_regression(C: float) -> LogisticRegression:
    """Logistic regression with regularisation strength C.

    scikit-learn 1.10 renamed the strength parameter (alpha = 1 / C) and deprecates C,
    so the name that exists in the installed version is used.
    """
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        strength = {"alpha": 1.0 / C}
    else:
        strength = {"C": C}
    return LogisticRegression(
        class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE, **strength
    )


def build_sentiment_pipeline(C: float = 1.0) -> Pipeline:
    """TF-IDF (unigrams and bigrams) followed by a class-balanced logistic regression."""
    return Pipeline([("tfidf", build_tfidf_vectorizer()), ("classifier", _logistic_regression(C))])


def out_of_fold_sentiment(
    reviews: pd.DataFrame, C: float = 1.0, n_splits: int = 5
) -> pd.DataFrame:
    """Predict sentiment for every review with a model that never saw its restaurant.

    All reviews of one restaurant are held out together (GroupKFold), so the
    predictions measure how well the model works on unseen restaurants.
    Returns probabilities and the predicted label, aligned with reviews.index.
    """
    labels = rating_to_sentiment(reviews["rating"])
    probabilities = cross_val_predict(
        build_sentiment_pipeline(C),
        reviews["review"],
        labels,
        groups=reviews["restaurant"],
        cv=GroupKFold(n_splits=n_splits),
        method="predict_proba",
    )
    out = pd.DataFrame(probabilities, columns=[f"p_{label}" for label in LABELS], index=reviews.index)
    out["predicted_sentiment"] = np.array(LABELS)[probabilities.argmax(axis=1)]
    return out


def top_terms_per_class(pipeline: Pipeline, n: int = 15) -> dict[str, list[tuple[str, float]]]:
    """Return the n terms with the largest weight for each sentiment class."""
    terms = np.array(pipeline.named_steps["tfidf"].get_feature_names_out())
    classifier = pipeline.named_steps["classifier"]
    result = {}
    for index, label in enumerate(classifier.classes_):
        order = np.argsort(classifier.coef_[index])[::-1][:n]
        result[label] = [(terms[i], float(classifier.coef_[index][i])) for i in order]
    return result
