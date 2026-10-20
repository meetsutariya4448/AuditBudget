"""A10 release: final tests, privacy/public-asset audit of tracked files, compute summary; `--archive` builds dist/.

Usage: python scripts/release.py            # tests + audit + compute evidence (commit afterwards)
       python scripts/release.py --archive  # dist/AuditBudget_v1.0.1.zip from the committed HEAD + dist/SHA256SUMS.txt
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from auditbudget.utils import environment_record  # noqa: E402

PATTERNS = {"local path": re.compile("/" + "Users/|/" + "private/(var|tmp)|/" + "home/"), "user name": re.compile("meet" + "sutariya", re.I),
            "aws key": re.compile(r"AKIA[0-9A-Z]{16}"), "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
            "secret assignment": re.compile(r"(?i)(secret|password|api_key|token)\s*[:=]\s*['\"][^'\"]{8,}")}
ROW_COLUMNS = {"response_id", "source_id", "response_text", "context_text", "question_text", "text", "span_text", "meta"}
EMAIL_OK = {"noreply@anthropic.com"}
# The owner explicitly authorized this public repository destination. Exempt
# only its canonical URL from the username check, never local paths or secrets.
AUTHORIZED_GITHUB_URL = re.compile(
    r"https://github\.com/" + "meet" + r"sutariya4448/AuditBudget\b"
)


def tracked() -> list[Path]:
    return [ROOT / p for p in subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).split()]


def audit() -> dict:
    files = tracked()
    hits = []
    # raw-text leakage: 3,000 deterministic 60-character snippets from contexts and responses must not appear anywhere
    src = pd.read_parquet(ROOT / "data/derived/features/input_view.parquet", columns=["context_text", "response_text"])
    rng = random.Random(20261012)
    texts = [t for t in list(src.context_text.unique()) + list(src.response_text) if len(t) > 120]
    snippets = set()
    for t in rng.sample(texts, 3000):
        i = rng.randrange(0, len(t) - 60)
        snippets.add(t[i:i + 60])
    big = []
    for p in files:
        if p.stat().st_size > 5_000_000:
            big.append(str(p.relative_to(ROOT)))
        if p.suffix in (".png", ".parquet", ".joblib"):
            if p.suffix in (".parquet", ".joblib"):
                hits.append(f"{p.relative_to(ROOT)}: binary data/model file tracked")
            continue
        txt = p.read_text(errors="ignore")
        for name, pat in PATTERNS.items():
            checked = AUTHORIZED_GITHUB_URL.sub("[authorized repository]", txt) if name == "user name" else txt
            if pat.search(checked):
                hits.append(f"{p.relative_to(ROOT)}: {name}")
        for e in set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", txt)) - EMAIL_OK:
            hits.append(f"{p.relative_to(ROOT)}: email {e}")
        if any(s in txt for s in snippets):
            hits.append(f"{p.relative_to(ROOT)}: raw passage/response snippet")
        if p.suffix == ".csv":
            cols = set(pd.read_csv(p, nrows=0).columns)
            if cols & ROW_COLUMNS:
                hits.append(f"{p.relative_to(ROOT)}: row-level columns {sorted(cols & ROW_COLUMNS)}")
    return {"tracked_files": len(files), "snippets_checked": len(snippets), "hits": hits, "oversized_files": big,
            "status": "PASS" if not hits and not big else "FAIL"}


def main() -> int:
    if "--archive" in sys.argv:
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip():
            raise SystemExit("commit the release state first")
        head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dist = ROOT / "dist"
        dist.mkdir(exist_ok=True)
        z = dist / "AuditBudget_v1.0.1.zip"
        subprocess.run(["git", "archive", "--format=zip", f"--prefix=AuditBudget_v1.0.1/", "-o", str(z), "HEAD"], cwd=ROOT, check=True)
        digest = hashlib.sha256(z.read_bytes()).hexdigest()
        (dist / "SHA256SUMS.txt").write_text(f"{digest}  {z.name}\n")
        (dist / "RELEASE_NOTE.txt").write_text(f"AuditBudget v1.0.1 local release archive built from commit {head} with git archive (tracked files only).\n"
                                               "Not published. Raw data, row-level references, fitted models and predictions are excluded; reacquire with scripts/acquire.py.\n")
        print(z.name, f"{z.stat().st_size / 1e6:.2f} MB", digest, "commit", head)
        return 0
    tests = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
    summary = tests.stdout.strip().splitlines()[-1]
    files = {f.name: sum(1 for line in f.read_text().splitlines() if line.startswith("def test_")) for f in sorted((ROOT / "tests").glob("test_*.py"))}
    (ROOT / "evidence" / "test_results.json").write_text(json.dumps({
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_head_before_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "command": "pytest -o addopts= -q", "summary": summary, "returncode": tests.returncode, "test_functions_per_file": files,
        "note": "parametrized cases expand the collected count beyond the number of test functions"}, indent=1) + "\n")
    a = audit()
    (ROOT / "evidence" / "public_asset_audit.json").write_text(json.dumps(a, indent=1) + "\n")
    ev = {p: json.loads((ROOT / "evidence" / p).read_text()) for p in ("development_runs.json", "replay_run_manifest.json", "evaluation_manifest.json",
                                                                     "challenger_preflight.json", "formula_checks.json", "reproduction.json")}
    compute = {"environment": environment_record(), "paid_services_usd": 0, "cloud_resources": "none",
               "development_grid_seconds": ev["development_runs.json"]["total_runtime_seconds"],
               "development_peak_process_rss_mib": ev["development_runs.json"]["peak_process_rss_mib"],
               "max_candidate_peak_extra_rss_mib": max(c.get("fit_peak_extra_rss_mib", 0) for c in ev["development_runs.json"]["candidates"]),
               "estimator_validation_seconds": ev["formula_checks.json"]["runtime_seconds"],
               "test_evaluation_seconds": ev["evaluation_manifest.json"]["runtime_seconds"],
               "replay_seconds": ev["replay_run_manifest.json"]["replay_wall_seconds"], "replay_records": ev["replay_run_manifest.json"]["records"],
               "replay_peak_extra_rss_mib": ev["replay_run_manifest.json"]["replay_peak_extra_rss_mib"],
               "hhem_preflight": {k: ev["challenger_preflight.json"][k] for k in ("cold_start_seconds", "warm_seconds", "additional_rss_gib", "peak_rss_gib", "projected_all_17790_hours")},
               "hhem_scored_responses": 5286 + 2700, "hhem_weights_bytes": 438535352,
               "clean_reproduction_minutes": ev["reproduction.json"]["total_minutes"], "tests": summary}
    (ROOT / "evidence" / "compute_summary.json").write_text(json.dumps(compute, indent=1) + "\n")
    print("tests:", summary, "| audit:", a["status"], a["hits"][:10], "| files", a["tracked_files"])
    return 0 if tests.returncode == 0 and a["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
