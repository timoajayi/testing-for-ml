"""Pytest configuration shared across the local test suite."""

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
# Ensure the repository root is importable during test collection so `src`
# works without installing the project as a package first.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
