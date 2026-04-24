"""Minimal sentiment-classification wrapper used by the CLI and tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline


def _clean_text(text: pd.Series) -> pd.Series:
    """Normalize the raw review text before vectorization."""

    # The IMDb data contains HTML line-break tags such as `<br />`.
    # Replacing them once here keeps training and inference behavior aligned.

    return text.fillna("").str.replace(r"<br\s*/?>", " ", regex=True)


class SentimentClassifier:
    """Small wrapper around the scikit-learn pipeline used in this project."""

    def __init__(self) -> None:
        self.model: Pipeline | None = None
        self.labels: np.ndarray | None = None

    def fit(self, X: pd.Series, y: pd.Series) -> None:
        """Fit a TF-IDF + logistic regression sentiment model."""

        self.labels = np.asarray(y.unique())
        cleaned_X = _clean_text(X)

        # Keep the pipeline simple and deterministic so it is easy to explain,
        # serialize, and reload in later chapters.
        self.model = Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                    ),
                ),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        self.model.fit(cleaned_X, y)

    def predict(self, X: pd.Series) -> np.ndarray:
        """Predict sentiment labels for a series of reviews."""

        if self.model is None:
            raise ValueError("Model is not loaded or trained.")
        cleaned_X = _clean_text(X)
        return self.model.predict(cleaned_X)

    def score(self, X: pd.Series, y: pd.Series) -> dict:
        """Return a compact metric summary for quick inspection."""

        y_pred = self.predict(X)
        accuracy = accuracy_score(y, y_pred)
        metrics = precision_recall_fscore_support(y, y_pred, average="weighted")
        return {
            "Accuracy": round(accuracy, 2),
            "Precision": round(metrics[0], 2),
            "Recall": round(metrics[1], 2),
            "F1": round(metrics[2], 2),
        }

    def save(self, path: str) -> None:
        """Serialize the fitted pipeline with `skops`."""

        if self.model is None:
            raise ValueError("Model is not trained.")
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        with path_obj.open("wb") as f_out:
            sio.dump(self.model, f_out)

    def load(self, path: str) -> None:
        """Load a previously saved pipeline from disk."""

        # `skops` requires an explicit allow-list for deserialization.
        trusted = ["sklearn", "numpy", "scipy"]
        self.model = sio.load(Path(path), trusted=trusted)
