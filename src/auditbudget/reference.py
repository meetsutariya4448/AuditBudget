"""Restricted reference-label store access.

Development code can read labels only for development sources. Official-test labels require a committed, unchanged
lock manifest. These are programmatic accident-prevention boundaries, not cryptographic secrecy.
"""
from __future__ import annotations

import pandas as pd

from .utils import DERIVED, MANIFESTS, REFERENCE_DIR, ROOT, git_is_clean, read_json, sha256_file

REFERENCE_PATH = REFERENCE_DIR / "response_targets.parquet"
PARTITIONS_PATH = DERIVED / "partitions.parquet"
LOCK_PATH = MANIFESTS / "lock_manifest.json"


class TestLabelAccessError(PermissionError):
    pass


def _partitions() -> pd.DataFrame:
    return pd.read_parquet(PARTITIONS_PATH)


def load_development_labels(source_ids=None, columns=("response_id", "source_id", "model", "y_primary", "y_nonimplicit")) -> pd.DataFrame:
    parts = _partitions()
    dev_ids = set(parts.loc[parts.partition.isin(["fit", "tune", "calibration"]), "source_id"])
    test_ids = set(parts.loc[parts.official_split == "test", "source_id"])
    if source_ids is None:
        source_ids = dev_ids
    source_ids = set(source_ids)
    if source_ids & test_ids:
        raise TestLabelAccessError(f"development label request includes {len(source_ids & test_ids)} official-test sources")
    if not source_ids <= dev_ids:
        raise TestLabelAccessError("development label request includes sources outside fit/tune/calibration")
    ref = pd.read_parquet(REFERENCE_PATH, columns=list(columns))
    return ref[ref.source_id.isin(source_ids)].reset_index(drop=True)


def verify_lock(require_committed: bool = True) -> dict:
    if not LOCK_PATH.exists():
        raise TestLabelAccessError("no lock manifest: official-test labels are unavailable before the lock")
    lock = read_json(LOCK_PATH)
    mismatched = [p for p, h in lock["artifacts"].items() if not (ROOT / p).exists() or sha256_file(ROOT / p) != h]
    if mismatched:
        raise TestLabelAccessError(f"locked artifacts changed or missing: {mismatched[:5]}")
    if require_committed:
        import subprocess

        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "manifests/lock_manifest.json"], cwd=ROOT, capture_output=True)
        if tracked.returncode != 0:
            raise TestLabelAccessError("lock manifest is not committed")
        locked_tracked = [p for p in lock["artifacts"] if subprocess.run(["git", "ls-files", "--error-unmatch", p], cwd=ROOT, capture_output=True).returncode == 0]
        if not git_is_clean(["manifests/lock_manifest.json", *locked_tracked]):
            raise TestLabelAccessError("lock manifest or locked tracked files have uncommitted changes")
    return lock


def load_test_reference(columns=("response_id", "source_id", "model", "quality", "y_primary", "y_nonimplicit", "eligible_good")) -> pd.DataFrame:
    verify_lock()
    parts = _partitions()
    test_ids = set(parts.loc[parts.official_split == "test", "source_id"])
    ref = pd.read_parquet(REFERENCE_PATH, columns=list(columns))
    return ref[ref.source_id.isin(test_ids)].reset_index(drop=True)
