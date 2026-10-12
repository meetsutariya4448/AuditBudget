"""Execute both notebooks from fresh kernels in order (errors fail), audit outputs, write evidence/notebook_execution_ledger.json."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["01_review_budget_decision.ipynb", "02_difference_estimator_walkthrough.ipynb"]
FORBIDDEN = [re.compile(p) for p in ["/" + "Users/", "/" + "private/", "meet" + "sutariya", r"AKIA[0-9A-Z]{16}", "Traceback"]]


def audit(nb) -> list[str]:
    probs = []
    for i, c in enumerate(nb.cells):
        for o in c.get("outputs", []):
            if o.output_type == "error":
                probs.append(f"cell {i}: error output")
            if o.output_type == "stream" and o.name == "stderr" and o.text.strip():
                probs.append(f"cell {i}: stderr: {o.text.strip()[:100]}")
            text = json.dumps({k: v for k, v in o.items() if k != "data"}) + json.dumps({k: v for k, v in o.get("data", {}).items() if not k.startswith("image/")})
            probs += [f"cell {i}: forbidden pattern {p.pattern}" for p in FORBIDDEN if p.search(text)]
    return probs


def main() -> int:
    ledger = {"executed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "runner": "nbclient, fresh kernel per notebook, allow_errors=False",
              "python": platform.python_version(), "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
              "notebooks": []}
    failed = False
    for name in NOTEBOOKS:
        path = ROOT / "notebooks" / name
        nb = nbformat.read(path, as_version=4)
        for c in nb.cells:
            if c.cell_type == "code":
                c.outputs, c.execution_count = [], None
        t0 = time.perf_counter()
        status = "passed"
        try:
            NotebookClient(nb, timeout=1200, kernel_name="python3", allow_errors=False, resources={"metadata": {"path": str(path.parent)}}).execute()
        except Exception as exc:
            status = f"failed: {type(exc).__name__}: {str(exc)[-300:]}"
        for c in nb.cells:
            c.metadata.pop("execution", None)
        probs = audit(nb)
        n_code = sum(c.cell_type == "code" for c in nb.cells)
        ok = status == "passed" and not probs
        failed |= not ok
        if ok:
            nbformat.write(nb, path)
        ledger["notebooks"].append({"notebook": f"notebooks/{name}", "status": status, "runtime_seconds": round(time.perf_counter() - t0, 1),
                                    "code_cells": n_code, "execution_counts_in_order": [c.execution_count for c in nb.cells if c.cell_type == "code"] == list(range(1, n_code + 1)),
                                    "audit_problems": probs, "executed_sha256": hashlib.sha256(path.read_bytes()).hexdigest() if ok else None})
        print(name, status, f"{ledger['notebooks'][-1]['runtime_seconds']}s", probs)
    (ROOT / "evidence" / "notebook_execution_ledger.json").write_text(json.dumps(ledger, indent=1) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
