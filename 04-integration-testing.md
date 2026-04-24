# Integration Testing for ML Workflows

Once the model has a CLI, we can test the whole workflow the way a user would actually use it. That is what makes integration tests valuable: they cover command wiring, file creation, serialization, and prediction output together.

```mermaid
flowchart LR
    A["CliRunner"] --> B["train command"]
    A --> C["predict command"]
    B --> D["model artifact written"]
    C --> E["prediction.csv written"]
    D --> F["Assertions on outputs and files"]
    E --> F
```

In this chapter we write three end-to-end checks:

1. Training creates a model file.
2. Single-review prediction returns a label and writes a CSV.
3. Batch prediction keeps the expected schema and row count.

## Why use `CliRunner`?

`click` ships with `CliRunner`, which lets us invoke commands in tests without spawning a real shell process. That keeps the tests fast while still exercising the actual CLI functions and their outputs.

We create [tests/test_model.py](tests/test_model.py):

```python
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

    assert list(prediction.columns) == ["text", "label"]
    assert len(prediction) == len(source)

    prediction_path.unlink()
    model_path.unlink()
```

## What each test is proving

- `test_train` checks that the training command completes successfully and produces a real model artifact.
- `test_predict_review` checks the most user-visible prediction path: one review in, one label out, plus a saved CSV.
- `test_predict_from_csv` checks the batch path and confirms that the CLI keeps one prediction per input row.

These are intentionally small tests, but they already catch a useful range of regressions:

- broken CLI arguments,
- missing model files,
- serialization issues,
- changed output messages,
- malformed prediction exports.

## Run the test suite

After installing the dependencies from [requirements.txt](requirements.txt), you can run:

```bash
python -m pytest
```

> **Warning:** Running the test suite will delete `data/prediction.csv` if it already exists.

If the tests fail, work from the outside in:

1. Read the failing assertion carefully.
2. Check whether the CLI command still matches the expected behavior.
3. Verify that the model or prediction file is being created where the test expects it.
4. Rerun the single failing test before rerunning the full suite.

That debugging loop is exactly why integration tests are so useful in ML repos: they turn a vague "the workflow feels broken" problem into a specific failing behavior you can fix.
