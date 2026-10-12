import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from auditbudget.utils import DERIVED, RAW, REFERENCE_DIR  # noqa: E402

HAVE_DATA = (RAW / "response.jsonl").exists() and (REFERENCE_DIR / "response_targets.parquet").exists() and (DERIVED / "partitions.parquet").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="private pinned data not present; run scripts/acquire.py, validate.py, split.py")
