"""A1 dataset verification: schema/grain/membership/offset/quality/label validation, SQL reconciliation, content audit.

Writes private tables (Git-ignored) and aggregate audit outputs. Exits non-zero on any contract failure.
"""
from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd  # noqa: E402

from auditbudget import content, db  # noqa: E402
from auditbudget.data import LABEL_TYPES, load_all  # noqa: E402
from auditbudget.labels import build_reference_targets  # noqa: E402
from auditbudget.utils import (DERIVED, EVIDENCE, MANIFESTS, REFERENCE_DIR, REPORTS, TABLES, read_json, sha256_file,  # noqa: E402
                               write_json)

# Registered expectations from the blueprint's dataset reverification (02_dataset_and_label_contract.md)
EXPECT = {
    "sources": 2965, "responses": 17790, "spans": 14289, "test_sources": 450, "test_responses": 2700,
    "train_sources": 2515, "train_responses": 15090, "primary_positive_all": 7664,
    "test_primary_positive": 943, "test_nonimplicit_positive": 894,
    "quality": {"good": 17617, "truncated": 29, "incorrect_refusal": 144},
    "label_types": {"Evident Conflict": 5324, "Evident Baseless Info": 6237, "Subtle Baseless Info": 2527, "Subtle Conflict": 201},
    "implicit_true_spans": 1928, "due_to_null_spans": 1642,
    "train_task_sources": {"Data2txt": 883, "QA": 839, "Summary": 793}, "test_task_sources": {"Data2txt": 150, "QA": 150, "Summary": 150},
    "exact_duplicate_groups": 1,
}


def main() -> int:
    t0 = time.time()
    manifest = read_json(MANIFESTS / "data_manifest.json")
    if manifest.get("status") != "PASS":
        raise SystemExit("data manifest is not PASS; run scripts/acquire.py")
    sources, responses, spans = load_all()
    targets = build_reference_targets(responses, spans)
    split_of = responses.groupby("source_id").split.first()

    DERIVED.mkdir(parents=True, exist_ok=True)
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    sources.to_parquet(DERIVED / "sources.parquet", index=False)
    responses.drop(columns=["quality"]).to_parquet(DERIVED / "responses.parquet", index=False)
    spans.to_parquet(REFERENCE_DIR / "annotations.parquet", index=False)
    targets.to_parquet(REFERENCE_DIR / "response_targets.parquet", index=False)

    # ---- DuckDB relational contract (A1 queries) ----
    con = db.connect({"sources": sources, "responses": responses, "annotations": spans, "reference_targets": targets})
    sql = {name: db.run_sql(con, name) for name in ["01_grain.sql", "02_membership.sql", "03_annotation_join.sql",
                                                     "04_task_model_counts.sql", "05_missingness.sql", "09_label_reconciliation.sql"]}
    checks: list[dict] = []

    def check(name, observed, expected):
        ok = observed == expected
        checks.append({"check": name, "observed": observed, "expected": expected, "pass": bool(ok)})

    g = sql["01_grain.sql"].set_index("tbl")
    check("sources rows", int(g.loc["sources", "n_rows"]), EXPECT["sources"])
    check("responses rows", int(g.loc["responses", "n_rows"]), EXPECT["responses"])
    check("annotation rows", int(g.loc["annotations", "n_rows"]), EXPECT["spans"])
    for t in ["sources", "responses", "response_source_model", "annotations"]:
        check(f"duplicate keys {t}", int(g.loc[t, "duplicate_keys"]), 0)
    for t in ["responses_missing_source", "sources_without_responses", "annotations_missing_response"]:
        check(t, int(g.loc[t, "n_rows"]), 0)
    m = sql["02_membership.sql"]
    check("membership pattern (6 responses, 6 models, 6 whitelisted, 1 split)", m[["n_responses", "n_models", "n_whitelisted", "n_splits"]].values.tolist(), [[6, 6, 6, 1]])
    check("sources with full membership", int(m.n_sources.sum()), EXPECT["sources"])
    a = sql["03_annotation_join.sql"].set_index("split")
    check("left join keeps response grain", int(a.joined_rows.sum()), EXPECT["responses"])
    check("SQL primary positives (all)", int(a.primary_positive.sum()), EXPECT["primary_positive_all"])
    check("SQL test primary positives", int(a.loc["test", "primary_positive"]), EXPECT["test_primary_positive"])
    check("SQL test non-implicit positives", int(a.loc["test", "nonimplicit_positive"]), EXPECT["test_nonimplicit_positive"])
    check("Python primary positives equal SQL", int(targets.y_primary.sum()), int(a.primary_positive.sum()))
    check("Python non-implicit positives equal SQL", int(targets.y_nonimplicit.sum()), int(a.nonimplicit_positive.sum()))
    check("Python span total equals SQL", int(targets.n_spans.sum()), int(a.total_spans.sum()))
    tm = sql["04_task_model_counts.sql"]
    check("every split x task x model cell equals source count", bool(tm.equals_source_count.all()), True)
    src_split = sources.assign(split=sources.source_id.map(split_of))
    check("train task sources", src_split[src_split.split == "train"].task_type.value_counts().sort_index().to_dict(), EXPECT["train_task_sources"])
    check("test task sources", src_split[src_split.split == "test"].task_type.value_counts().sort_index().to_dict(), EXPECT["test_task_sources"])
    check("quality counts", responses.quality.value_counts().to_dict(), EXPECT["quality"])
    check("label type counts", {k: int(v) for k, v in spans.label_type.value_counts().items()}, EXPECT["label_types"])
    check("implicit_true spans", int(spans.implicit_true.sum()), EXPECT["implicit_true_spans"])
    check("due_to_null spans", int(spans.due_to_null.sum()), EXPECT["due_to_null_spans"])
    rec = sql["09_label_reconciliation.sql"]
    check("primary >= non-implicit in every split x task x model cell", bool(rec.primary_ge_nonimplicit.all()), True)
    check("reconciliation cell total", int(rec.n.sum()), EXPECT["responses"])

    # ---- content audit (label independent) ----
    t1 = time.time()
    audit = content.content_audit(sources, split_of)
    audit_seconds = time.time() - t1
    ps = audit["per_source"]
    ps.to_parquet(DERIVED / "content_components.parquet", index=False)
    summ = content.summarize_audit(audit)
    exact_groups = int(summ.query("section == 'components_EXACT' and metric == 'multi_source_components'").value.iloc[0])
    check("normalized exact duplicate groups", exact_groups, EXPECT["exact_duplicate_groups"])
    check("exact pairs crossing official split", int(summ.query("metric == 'exact_pairs_cross_official_split'").value.iloc[0]), 0)

    failed = [c for c in checks if not c["pass"]]
    TABLES.mkdir(parents=True, exist_ok=True)
    summ.to_csv(TABLES / "source_content_audit.csv", index=False)
    near = audit["pairs"].sort_values("jaccard", ascending=False)
    pd.DataFrame({"pair_rank": range(1, len(near) + 1), "jaccard": near.jaccard.round(6).to_numpy(), "intersection_shingles": near.intersection.to_numpy(),
                  "task_i": near.task_i.to_numpy(), "task_j": near.task_j.to_numpy(), "official_split_i": near.split_i.to_numpy(),
                  "official_split_j": near.split_j.to_numpy()}).to_csv(TABLES / "near_duplicate_pairs_ge_0.5.csv", index=False)
    ann = pd.concat([
        spans.label_type.value_counts().rename_axis("value").reset_index().assign(field="label_type"),
        pd.DataFrame({"field": ["implicit_true", "due_to_null", "meta_null", "implicit_flag_missing", "null_flag_missing", "spans_total",
                                "responses_with_spans", "responses_with_multiple_spans", "responses_mixed_implicit", "responses_only_implicit"],
                      "value": ["true"] * 2 + ["null"] + ["missing"] * 2 + ["all"] * 5,
                      "count": [int(spans.implicit_true.sum()), int(spans.due_to_null.sum()), int(spans.meta.isna().sum()),
                                int(spans.implicit_flag_missing.sum()), int(spans.null_flag_missing.sum()), len(spans),
                                int((targets.n_spans > 0).sum()), int((targets.n_spans > 1).sum()),
                                int(((targets.n_implicit_spans > 0) & (targets.n_nonimplicit_spans > 0)).sum()),
                                int(((targets.n_implicit_spans > 0) & (targets.n_nonimplicit_spans == 0)).sum())]}),
        responses.quality.value_counts().rename_axis("value").reset_index().assign(field="quality"),
    ])[["field", "value", "count"]]
    ann.to_csv(TABLES / "annotation_audit.csv", index=False)
    rec.to_csv(TABLES / "label_crosstab.csv", index=False)
    sql["05_missingness.sql"].to_csv(TABLES / "missingness.csv", index=False)

    out = {
        "stage": "A1", "status": "PASS" if not failed else "FAIL", "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "input_sha256": {k: v["sha256"] for k, v in manifest["files"].items()},
        "checks": checks, "failed": failed,
        "content_audit_seconds": round(audit_seconds, 2),
        "private_outputs": {p: sha256_file(DERIVED.parent.parent / p) for p in
                            ["data/derived/sources.parquet", "data/derived/responses.parquet", "data/reference/annotations.parquet",
                             "data/reference/response_targets.parquet", "data/derived/content_components.parquet"]},
        "sql_outputs": {k: v.to_dict(orient="records") for k, v in sql.items() if k in ("01_grain.sql", "02_membership.sql", "03_annotation_join.sql")},
        "runtime_seconds": round(time.time() - t0, 2),
    }
    write_json(EVIDENCE / "a1_validation.json", out)
    write_report(checks, summ, ann, rec)
    print(f"A1 {out['status']}: {len(checks) - len(failed)}/{len(checks)} checks; runtime {out['runtime_seconds']} s")
    for c in failed:
        print("FAILED", c)
    return 0 if not failed else 1


def write_report(checks, summ, ann, rec) -> None:
    lines = ["# Data quality report (A1)", "", "Generated by `scripts/validate.py` from the SHA-256-pinned RAGTruth files. All counts are",
             "dataset audits, not model results. No raw passages or row-level records appear here.", "",
             "## Contract checks", "", "| Check | Observed | Expected | Pass |", "|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {c['check']} | {c['observed']} | {c['expected']} | {'yes' if c['pass'] else 'NO'} |")
    lines += ["", "## Annotation audit", "", "| Field | Value | Count |", "|---|---|---:|"]
    for r in ann.itertuples():
        lines.append(f"| {r.field} | {r.value} | {r.count} |")
    lines += ["", "Primary label = any span (implicit_true included); non-implicit sensitivity = any span with implicit_true false.",
              "Quality flags (truncated, incorrect_refusal) are kept separate and never used as features or as labels.", "",
              "## Content audit", "", "| Section | Task | Metric | Value |", "|---|---|---|---:|"]
    for r in summ.itertuples():
        lines.append(f"| {r.section} | {r.task_type} | {r.metric} | {r.value:g} |")
    lines += ["", "Near-duplicate policy: word 5-shingles, exact all-pair Jaccard (sparse incidence products), threshold 0.90",
              "(P90, primary), sensitivities 0.95 and exact-only; every source has at least 50 canonical tokens, so all are eligible.", ""]
    (REPORTS / "data_quality.md").write_text("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
