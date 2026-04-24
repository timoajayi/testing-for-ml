"""Click-based CLI for training and running the sentiment model."""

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

    # Saving is optional so the command can still be used for quick experiments.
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

    # Support three modes:
    # 1. no input -> use the default IMDb test split
    # 2. --review -> predict one review from the command line
    # 3. --data -> predict every row in a CSV file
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

    # Write predictions to disk so the CLI behaves like a small batch tool too.
    prediction_path = Path("./data/prediction.csv")
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    df_pred = pd.DataFrame({"text": df["text"], "label": sentiment})
    df_pred.to_csv(prediction_path, index=False)

    # For a single review, print the label directly for convenience.
    if review is not None:
        click.echo(f"Sentiment of the review: {int(sentiment[0])}")


if __name__ == "__main__":
    cli()
