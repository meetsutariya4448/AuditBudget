"""A10 clean reproduction: fresh clone + fresh environment from uv.lock, rebuild every stage from frozen inputs, compare.

Frozen inputs reused: the two SHA-256-pinned RAGTruth files and (optional challenger) the HHEM score files, whose
re-scoring takes about an hour of CPU and is not part of the core pipeline. Everything else is recomputed.
Comparison rules (protocol): data/split/sample hashes and selections exact; probabilities atol 1e-8 / rtol 1e-6;
selection, tie or lambda changes are material divergences.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "AuditBudget_repro_tmp"


def run(cmd, cwd, log):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env={"PATH": "/opt/homebrew/bin:/usr/bin:/bin", "HOME": str(Path.home())})
    log.append({"cmd": " ".join(str(c) for c in cmd[1:] if "/" not in str(c) or "scripts/" in str(c)), "returncode": p.returncode, "seconds": round(time.time() - t0, 1),
                "tail": (p.stdout + p.stderr).strip().splitlines()[-1:] if p.returncode == 0 else (p.stdout + p.stderr).strip().splitlines()[-15:]})
    if p.returncode != 0:
        raise SystemExit(f"stage failed: {cmd}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p.stdout


def main() -> int:
    t0 = time.time()
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.parent.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    log: list = []
    run(["git", "clone", "-q", str(ROOT), str(WORK)], ROOT.parent, log)
    run(["uv", "sync", "--frozen", "-q"], WORK, log)
    py = str(WORK / ".venv" / "bin" / "python")
    run([py, "scripts/acquire.py", "--reuse-from", str(ROOT / "data" / "raw"), "--no-network"], WORK, log)
    (WORK / "data" / "raw" / "RAGTruth_LICENSE.txt").write_bytes((ROOT / "data" / "raw" / "RAGTruth_LICENSE.txt").read_bytes())
    for stage in ["validate.py", "split.py", "develop.py", "validate_estimators.py", "dry_run_replay.py"]:
        run([py, f"scripts/{stage}"], WORK, log)
    (WORK / "artifacts" / "predictions").mkdir(parents=True, exist_ok=True)
    for f in ("hhem_scores_tune_calibration.parquet", "hhem_scores_test.parquet"):
        shutil.copyfile(ROOT / "artifacts" / "predictions" / f, WORK / "artifacts" / "predictions" / f)
    hf = WORK / "hf_cache"
    for sub in ("hhem/model.safetensors", "flan-t5-base/config.json", "flan-t5-base/tokenizer.json"):
        (hf / sub).parent.mkdir(parents=True, exist_ok=True)
        (hf / sub).symlink_to(ROOT / "hf_cache" / sub)
    run([py, "scripts/challenger_develop.py"], WORK, log)

    # lock reproduction: every locked artifact hash must be reproduced from the clean rebuild
    lock = json.loads((ROOT / "manifests" / "lock_manifest.json").read_text())
    import hashlib

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    lock_cmp = {}
    VOLATILE = ("utc", "seconds", "rss", "acquisition", "upstream_provenance", "license", "requirements_lock_sha256", "created", "verified")

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if not any(t in k for t in VOLATILE)}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o

    for p, h in lock["artifacts"].items():
        a, b = ROOT / p, WORK / p
        if not b.exists():
            lock_cmp[p] = "missing"
        elif sha(b) == h:
            lock_cmp[p] = "byte-identical"
        elif p.endswith(".json"):
            lock_cmp[p] = "identical except volatile fields" if strip(json.loads(a.read_text())) == strip(json.loads(b.read_text())) else "DIFFERENT"
        elif p.endswith(".joblib"):
            fp = subprocess.run([py, "-c", f"import sys,joblib; sys.path.insert(0,'src'); print(joblib.load('{p}').fingerprint())"], cwd=WORK,
                                capture_output=True, text=True).stdout.strip()
            fo = subprocess.run([sys.executable, "-c", f"import sys,joblib; sys.path.insert(0,'src'); print(joblib.load('{p}').fingerprint())"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
            lock_cmp[p] = "identical fitted parameters (fingerprint); pickle bytes differ (set ordering)" if fp and fp == fo else "DIFFERENT"
        else:
            lock_cmp[p] = "DIFFERENT"
    bad = {p: v for p, v in lock_cmp.items() if v in ("DIFFERENT", "missing")}
    lock_status = "all locked artifacts reproduced (byte-identical or semantically identical)" if not bad else f"divergent locked artifacts: {bad}"
    if bad:
        raise SystemExit(lock_status)
    # the committed lock refuses test access in the clone because volatile bytes differ (as designed); re-lock locally
    run([py, "scripts/freeze.py"], WORK, log)
    run(["git", "add", "-A"], WORK, log)
    run(["git", "-c", "user.name=repro", "-c", "user.email=repro@localhost", "commit", "-q", "-m", "reproduction-local lock"], WORK, log)
    mismatched = [p for p, v in lock_cmp.items() if v != "byte-identical"]
    missing = []
    run([py, "scripts/evaluate.py"], WORK, log)
    run([py, "scripts/replay_test.py"], WORK, log)
    run([py, "scripts/make_figures.py"], WORK, log)
    run([py, "scripts/write_reports.py"], WORK, log)
    tests = run([py, "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:cacheprovider"], WORK, log).strip().splitlines()[-1]

    # ---------------- comparisons ----------------
    cmp = {}
    for p in ["manifests/data_manifest.json"]:
        a, b = json.loads((ROOT / p).read_text()), json.loads((WORK / p).read_text())
        cmp["input_hashes_exact"] = {k: v["sha256"] for k, v in a["files"].items()} == {k: v["sha256"] for k, v in b["files"].items()}
    a, b = json.loads((ROOT / "manifests/split_manifest.json").read_text()), json.loads((WORK / "manifests/split_manifest.json").read_text())
    cmp["split_membership_exact"] = a["membership_hashes"] == b["membership_hashes"]
    a, b = json.loads((ROOT / "configs/selected_method.json").read_text()), json.loads((WORK / "configs/selected_method.json").read_text())
    cmp["selection_and_lambdas_exact"] = all(a[k] == b[k] for k in ("selected_config_id", "lambda_global", "lambda_pair", "sensitivity_lambdas", "base_fingerprint"))
    a, b = json.loads((ROOT / "configs/challenger_method.json").read_text()), json.loads((WORK / "configs/challenger_method.json").read_text())
    cmp["challenger_lambdas_exact"] = a["lambda_global"] == b["lambda_global"] and a["lambda_pair"] == b["lambda_pair"]
    pa = pd.read_parquet(ROOT / "artifacts/predictions/test_probabilities.parquet").sort_values("response_id")
    pb = pd.read_parquet(WORK / "artifacts/predictions/test_probabilities.parquet").sort_values("response_id")
    assert list(pa.response_id) == list(pb.response_id)
    cols = [c for c in pa.columns if c.startswith("p_")]
    diff = float(np.max(np.abs(pa[cols].to_numpy() - pb[cols].to_numpy())))
    cmp["test_probabilities_within_tolerance"] = bool(np.allclose(pa[cols].to_numpy(), pb[cols].to_numpy(), atol=1e-8, rtol=1e-6))
    cmp["test_probabilities_max_abs_diff"] = diff
    ra = json.loads((ROOT / "evidence/replay_run_manifest.json").read_text())
    rb = json.loads((WORK / "evidence/replay_run_manifest.json").read_text())
    cmp["sample_id_hashes_exact"] = ra["sample_id_sha256"] == rb["sample_id_sha256"]
    tables = ["replay_summary.csv", "primary_comparisons.csv", "relative_reductions.csv", "practical_target.csv", "test_classifier_metrics.csv",
              "sensitivity_summary.csv", "paired_generator_summary.csv", "slice_summary.csv", "model_selection.csv", "lambda_selection.csv",
              "split_counts.csv", "synthetic_mc_checks.csv", "invalid_control_demo.csv"] + [p.name for p in sorted((ROOT / "reports/tables").glob("figure_*.csv"))]
    tcmp = {}
    for t in tables:
        x, y = ROOT / "reports/tables" / t, WORK / "reports/tables" / t
        if x.read_bytes() == y.read_bytes():
            tcmp[t] = "byte-identical"
            continue
        dx, dy = pd.read_csv(x), pd.read_csv(y)
        num = dx.select_dtypes("number").columns
        drop = [c for c in num if "seconds" in c or "rss" in c]
        same_keys = dx.drop(columns=num).equals(dy.drop(columns=num))
        close = np.allclose(dx[num.drop(drop)].to_numpy(dtype=float), dy[num.drop(drop)].to_numpy(dtype=float), atol=1e-8, rtol=1e-6, equal_nan=True)
        tcmp[t] = "within tolerance (runtime/RSS columns excluded)" if same_keys and close else "DIFFERENT"
    cmp["tables"] = tcmp
    la = json.loads((ROOT / "evidence/claim_ledger.json").read_text())["claims"]
    lb = json.loads((WORK / "evidence/claim_ledger.json").read_text())["claims"]
    from_runtime = {"dev_runtime", "replay_seconds"}
    cmp["claim_ledger_displays_identical"] = all(la[k]["display"] == lb[k]["display"] for k in la if k not in from_runtime)
    cmp["runtime_claims_this_run_vs_original"] = {k: [la[k]["display"], lb[k]["display"]] for k in from_runtime}
    ok = (cmp["input_hashes_exact"] and cmp["split_membership_exact"] and cmp["selection_and_lambdas_exact"] and cmp["sample_id_hashes_exact"]
          and cmp["test_probabilities_within_tolerance"] and cmp["claim_ledger_displays_identical"] and "DIFFERENT" not in tcmp.values())
    out = {"stage": "A10 clean reproduction", "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "source_commit": head,
           "procedure": "git clone of the committed repository into a separate directory; uv sync --frozen into a new .venv; frozen inputs reused "
                        "(pinned raw files; HHEM score files); every other stage recomputed",
           "lock_reproduction": lock_status, "locked_artifact_comparison": lock_cmp,
           "tests_in_clone": tests, "comparisons": cmp, "status": "PASS" if ok else "DIVERGENCE", "stages": log,
           "total_minutes": round((time.time() - t0) / 60, 1)}
    (ROOT / "evidence" / "reproduction.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("status", "lock_reproduction", "tests_in_clone", "total_minutes")}, indent=1))
    print(json.dumps({k: v for k, v in cmp.items() if k != "tables"}, indent=1), "\n", json.dumps(tcmp, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
