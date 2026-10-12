"""Paths, hashing and deterministic serialization helpers."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
RAW = ROOT / "data" / "raw"
DERIVED = ROOT / "data" / "derived"
FEATURES_DIR = DERIVED / "features"
REFERENCE_DIR = ROOT / "data" / "reference"
MANIFESTS = ROOT / "manifests"
ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
PREDICTIONS_DIR = ARTIFACTS / "predictions"
REPLAY_DIR = ARTIFACTS / "replay"
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"
EVIDENCE = ROOT / "evidence"
SQL_DIR = ROOT / "sql"

MASTER_SEED = 20261012


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """Git blob object ID (sha1 of 'blob <size>\\0' + bytes)."""
    data = Path(path).read_bytes()
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode())
    h.update(data)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_ids(ids: Iterable[Any]) -> str:
    """Order-sensitive hash of an ID sequence (newline-joined string forms)."""
    return sha256_text("\n".join(str(i) for i in ids))


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o.relative_to(ROOT)) if o.is_absolute() and ROOT in o.parents else str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def load_config(name: str) -> dict:
    return read_json(CONFIGS / name)


def rel(path: Path) -> str:
    """Repository-relative path string (never an absolute local path in outputs)."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return p.name


def git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def git_is_clean(paths: Iterable[str] | None = None) -> bool:
    cmd = ["git", "status", "--porcelain"]
    if paths:
        cmd += ["--", *paths]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return out.strip() == ""


def environment_record() -> dict:
    import importlib.metadata as md

    pkgs = {}
    for name in ["numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "duckdb", "matplotlib", "psutil", "joblib", "pytest"]:
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pkgs[name] = None
    import psutil

    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": _cpu_brand(),
        "physical_memory_bytes": psutil.virtual_memory().total,
        "logical_cpus": os.cpu_count(),
        "packages": pkgs,
        "blas": "Apple Accelerate (numpy build config)",
    }


def _cpu_brand() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return platform.processor()
