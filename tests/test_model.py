"""Integration tests for the CLI commands described in chapter 04."""

from pathlib import Path

import pandas as pd
from click.testing import CliRunner

from src.main import predict, train


def test_train() -> None:
    """Training should create a non-empty serialized model file."""

    path = Path("models/test_model.bin")
    runner = CliRunner()

    if path.exists():
        path.unlink()

    result = runner.invoke(
        train, ["--data", "data/imdb_small.csv", "--path", str(path)]
    )

    assert result.exit_code == 0
    assert path.exists()
    assert path.stat().st_size > 0
    assert result.output == (f"Model trained successfully\nModel saved to {path}\n")

    path.unlink()


def test_predict_review() -> None:
    """Predicting a single review should echo the label and write a CSV."""

    prediction_path = Path("data/prediction.csv")
    runner = CliRunner()

    if prediction_path.exists():
        prediction_path.unlink()

    result = runner.invoke(predict, ["--review", "This movie was great!"])

    assert result.exit_code == 0
    assert (
        result.output == "The prediction was successful\nSentiment of the review: 1\n"
    )
    assert prediction_path.exists()

    prediction = pd.read_csv(prediction_path)
    assert prediction.to_dict(orient="records") == [
        {"text": "This movie was great!", "label": 1}
    ]

    prediction_path.unlink()


def test_predict_from_csv() -> None:
    """Batch prediction should preserve the row count of the input CSV."""

    model_path = Path("models/test_model.bin")
    prediction_path = Path("data/prediction.csv")
    runner = CliRunner()

    # Train a dedicated test model so this test does not depend on any
    # pre-existing artifact in the repository.
    train_result = runner.invoke(
        train,
        ["--data", "data/imdb_small.csv", "--path", str(model_path)],
    )
    assert train_result.exit_code == 0

    if prediction_path.exists():
        prediction_path.unlink()

    result = runner.invoke(
        predict,
        ["--data", "data/imdb_small.csv", "--path", str(model_path)],
    )

    assert result.exit_code == 0
    assert result.output == "The prediction was successful\n"
    assert prediction_path.exists()

    prediction = pd.read_csv(prediction_path)
    source = pd.read_csv("data/imdb_small.csv")

    # The batch CLI should emit the expected schema and one prediction per row.
    assert list(prediction.columns) == ["text", "label"]
    assert len(prediction) == len(source)

    prediction_path.unlink()
    model_path.unlink()
