"""Build manifests/lock_manifest.json: hashes of code, configuration, data views, selected models, calibration maps,
coefficients, sampling designs and reporting rules. Commit it before any official-test evaluation."""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from auditbudget.utils import CONFIGS, EVIDENCE, MANIFESTS, ROOT, git_head, read_json, sha256_file, write_json  # noqa: E402

TRACKED_GLOBS = ["configs/*.json", "src/auditbudget/*.py", "sql/*.sql", "pyproject.toml", "uv.lock", "requirements/hhem.lock.txt",
                 "manifests/data_manifest.json", "manifests/split_manifest.json", "manifests/challenger_manifest.json", "docs/analysis_plan.md",
                 "reports/report_skeleton.md", "scripts/acquire.py", "scripts/validate.py", "scripts/split.py", "scripts/develop.py",
                 "scripts/hhem_challenger.py", "scripts/challenger_develop.py", "scripts/evaluate.py", "scripts/replay_test.py"]
PRIVATE = ["data/raw/response.jsonl", "data/raw/source_info.jsonl", "data/derived/partitions.parquet", "data/derived/features/input_view.parquet",
           "data/reference/response_targets.parquet", "artifacts/models/selected_base.joblib", "artifacts/models/calibration_sigmoid.joblib",
           "artifacts/models/calibration_isotonic.joblib", "artifacts/models/ablation_no_generator_base.joblib",
           "artifacts/models/ablation_no_generator_calibration_sigmoid.joblib", "artifacts/models/candidates/M01_overall_prior.joblib",
           "artifacts/models/candidates/M02_cell_prior.joblib", "artifacts/models/challenger_calibration_sigmoid.joblib",
           "artifacts/predictions/development_predictions.parquet", "hf_cache/hhem/model.safetensors", "hf_cache/flan-t5-base/config.json",
           "hf_cache/flan-t5-base/tokenizer.json"]


def main() -> int:
    gates = {
        "A1": read_json(EVIDENCE / "a1_validation.json")["status"], "A2": read_json(MANIFESTS / "split_manifest.json")["status"],
        "A5_formula_checks": read_json(EVIDENCE / "formula_checks.json")["status"],
        "dry_run": all(read_json(EVIDENCE / "dry_run_replay.json")["checks"].values()),
        "A6_decision": "PASS (secondary challenger)" if (CONFIGS / "challenger_method.json").exists() else "SKIP",
    }
    tests = subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True)
    last = tests.stdout.strip().splitlines()[-1] if tests.stdout.strip() else ""
    gates["tests"] = {"returncode": tests.returncode, "summary": last}
    if tests.returncode != 0 or gates["A1"] != "PASS" or gates["A2"] != "PASS" or gates["A5_formula_checks"] != "PASS" or not gates["dry_run"]:
        print(tests.stdout[-3000:])
        raise SystemExit(f"upstream gate failed: {gates}")
    files = sorted({p for g in TRACKED_GLOBS for p in ROOT.glob(g)})
    artifacts = {str(p.relative_to(ROOT)): sha256_file(p) for p in files}
    for p in PRIVATE:
        if (ROOT / p).exists():
            artifacts[p] = sha256_file(ROOT / p)
    protocol = read_json(CONFIGS / "protocol.json")
    sel = read_json(CONFIGS / "selected_method.json")
    ch = read_json(CONFIGS / "challenger_method.json") if (CONFIGS / "challenger_method.json").exists() else None
    lock = {
        "lock_id": "AuditBudget-lock-v1", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "parent_commit": git_head(), "protocol_id": protocol["protocol_id"],
        "upstream_gates": gates,
        "frozen_choices": {
            "selected_config": sel["selected_config_id"], "base_fingerprint": sel["base_fingerprint"], "primary_calibration": sel["primary_calibration"],
            "lambda_global": sel["lambda_global"], "lambda_pair": sel["lambda_pair"], "sensitivity_lambdas": sel["sensitivity_lambdas"],
            "constant_score_c": sel["constant_score_c"], "pair": sel["pair"],
            "challenger": None if ch is None else {"lambda_global": ch["lambda_global"], "lambda_pair": ch["lambda_pair"], "calibration": ch["calibration"],
                                                  "status": ch["status"]},
            "designs": protocol["designs"], "replay": protocol["replay"], "intervals": protocol["intervals"],
            "primary_comparisons": protocol["primary_comparisons"], "claim_rules": protocol["claim_rules"], "sensitivities": protocol["sensitivities"],
            "report_skeleton": "reports/report_skeleton.md"},
        "artifacts": artifacts,
        "rule": "Official-test labels are readable only while this manifest is committed and every listed artifact hash matches. Post-lock changes "
                "to listed files are documented deviations that require re-locking and regeneration of all affected outputs.",
    }
    write_json(MANIFESTS / "lock_manifest.json", lock)
    write_json(EVIDENCE / "test_results_prelock.json", {"run_utc": lock["created_utc"], "command": "pytest -q", "summary": last, "returncode": tests.returncode})
    print(f"lock written: {len(artifacts)} artifacts; tests: {last}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
