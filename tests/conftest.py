import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def pipeline():
    """Run the full pipeline once per test session (about one minute)."""
    import run_pipeline
    data, internals = run_pipeline.main(return_internals=True)
    return data, internals
