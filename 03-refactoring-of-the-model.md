# Refactoring the Model into Reusable Code

The training notebook is great for exploration, but notebooks are not the best place to keep logic that we want to reuse, test, and ship. In this chapter, we move the core modeling code into a small Python module and wrap it with a CLI.

```mermaid
flowchart LR
    A["Notebook<br>prototype"] --> B["SentimentClassifier<br>class"]
    B --> C["Reusable train / predict methods"]
    C --> D["CLI commands"]
    D --> E["Integration tests<br>(next chapter)"]
```

This refactor gives us three benefits:

- The modeling logic lives in one place instead of being copied between notebooks.
- We can save and reload the trained pipeline consistently.
- The next chapter can test the workflow end-to-end through real commands.

## Build a small model wrapper

We first create [src/sentiment_classifier.py](src/sentiment_classifier.py). The goal is not to build a big framework. We only want a thin wrapper around the scikit-learn pipeline we already trust from the notebook.

```python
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

        trusted = ["sklearn", "numpy", "scipy"]
        self.model = sio.load(Path(path), trusted=trusted)
```

### Why this structure works well

- `_clean_text` keeps the same HTML cleanup rule for both training and prediction.
- `fit`, `predict` and `score` expose a simple interface that mirrors the core scikit-learn workflow.
- `save` and `load` make the pipeline portable, which is essential once we move beyond the notebook.

## Add a CLI

Now we create [src/main.py](src/main.py). The CLI gives us a clean boundary around the model: train a model, load a model, and run predictions from either a single review or a CSV file.

```mermaid
flowchart TD
    A["python -m src.main train"] --> B["Load training data"]
    B --> C["Fit SentimentClassifier"]
    C --> D["Optionally save model"]
    E["python -m src.main predict"] --> F["Load saved model"]
    F --> G["Single review or CSV input"]
    G --> H["Write prediction.csv"]
```

```python
from pathlib import Path
from typing import cast

import click
import pandas as pd
from datasets import Dataset, disable_progress_bar, load_dataset

from src.sentiment_classifier import SentimentClassifier

disable_progress_bar()


def _load_dataframe(data: str | None, split: str | None = None) -> pd.DataFrame:
    """Load data either from a user-supplied CSV or from Hugging Face."""

    if data is not None:
        return pd.read_csv(data)
    if split is None:
        raise ValueError("A split must be provided when data is not supplied.")
    dataset = cast(Dataset, load_dataset("stanfordnlp/imdb", split=split))
    return cast(pd.DataFrame, dataset.to_pandas())


@click.group()
def cli() -> None:
    """Root command group for the sentiment-classification CLI."""

    pass


@cli.command()
@click.option(
    "--data",
    "-d",
    help="Path to the input data if you want to train the model on your own data.",
    default=None,
)
@click.option("--path", "-p", help="Path to save the model to.", default=None)
def train(data: str | None, path: str | None) -> None:
    """Train the model on either a CSV file or the default IMDb train split."""

    df = _load_dataframe(data, split="train")
    model = SentimentClassifier()
    model.fit(df["text"], df["label"])
    click.echo("Model trained successfully")

    if path is not None:
        model.save(path)
        click.echo(f"Model saved to {path}")


@cli.command()
@click.option(
    "--data",
    "-d",
    help="Path to the input data if you want to predict on your own data.",
    default=None,
)
@click.option(
    "--review", "-r", help="Review to predict the sentiment of.", default=None
)
@click.option("--path", "-p", help="Path to the model.", default="./models/model.bin")
def predict(data: str | None, review: str | None, path: str) -> None:
    """Predict sentiment for either a single review or a whole dataset."""

    if data is None and review is None:
        df = _load_dataframe(None, split="test")
    elif review is not None:
        df = pd.DataFrame({"text": [review]})
    else:
        df = _load_dataframe(data)

    model = SentimentClassifier()
    model.load(path)
    sentiment = model.predict(df["text"])
    click.echo("The prediction was successful")

    prediction_path = Path("./data/prediction.csv")
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    df_pred = pd.DataFrame({"text": df["text"], "label": sentiment})
    df_pred.to_csv(prediction_path, index=False)

    if review is not None:
        click.echo(f"Sentiment of the review: {int(sentiment[0])}")
```

### What the CLI buys us

- `train` works with either the default IMDb split or a local CSV file.
- `predict` supports three practical modes: test split, one review, or batch prediction from CSV.
- Both commands have a stable interface that tests can call directly.

## Try the commands

After installing the dependencies from [requirements.txt](requirements.txt), you can inspect the CLI from the repository root like this:

```bash
python -m src.main train --help
python -m src.main predict --help
```

For quick experiments, the local CSV in [data/imdb_small.csv](data/imdb_small.csv) is faster than downloading the full IMDb dataset each time.

## Exercise

Extend the CLI with one more command. A good next step is an `evaluate` command that:

- loads a saved model,
- reads labeled data from a CSV file,
- computes the `score` output,
- prints the metrics in a clean format.
