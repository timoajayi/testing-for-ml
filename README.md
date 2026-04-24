# Testing for Machine Learning

This repository teaches the basics of testing in machine learning workflows. It starts with a simple sentiment-classification baseline, then shows how to test the model's behavior, refactor it into a CLI, and validate both the code and the data around it.

## Learning Path

- [01 - Training a Machine Learning Model](01-eda-and-model-training.ipynb): Build and evaluate a baseline IMDb sentiment model.
- [02 - Behavioral Testing](02-behavioral-testing.ipynb): Check whether the saved model behaves sensibly on targeted examples.
- [03 - Refactoring into a CLI Tool](03-refactoring-of-the-model.md): Turn the model into reusable Python and Click-based CLI code.
- [04 - Integration Testing](04-integration-testing.md): Test the CLI commands end-to-end.
- [05 - Testing the Data (Optional)](05-OPTIONAL-testing-the-data.ipynb): Build a small `Great Expectations` project with data inspection, Checkpoints, and Data Docs.

## Code

- [src/main.py](src/main.py): CLI implementation
- [src/sentiment_classifier.py](src/sentiment_classifier.py): Model wrapper
- [tests/test_model.py](tests/test_model.py): Integration test solution

## Mermaid Diagrams

This repository contains Mermaid diagrams. If you want them to render in VS Code, we recommend installing the `Markdown Preview Mermaid Support` extension:

- [Install in VS Code](vscode:extension/bierner.markdown-mermaid)
- [View on Marketplace](https://marketplace.visualstudio.com/items?itemName=bierner.markdown-mermaid)

## Environment

Please make sure you **use this repository as a template** and set up a new virtual environment. You can use the following commands:

### **`macOS`**

```bash
pyenv local 3.11.3
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### **`Windows`**

For `Git Bash` CLI:

```bash
pyenv local 3.11.3
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For `PowerShell` CLI:

```powershell
pyenv local 3.11.3
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The [requirements.txt](requirements.txt) file contains all libraries and dependencies needed to execute the notebooks.

## Learning Objectives

By the end of this repository, you should be able to:

- Train and inspect a simple text-classification baseline.
- Write behavioral checks for model outputs.
- Package the model behind a small CLI.
- Add integration tests for training and prediction workflows.
- Build a small `Great Expectations` project that inspects data, runs Checkpoints, and generates Data Docs.
