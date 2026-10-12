import numpy as np
import pandas as pd
import pytest
from conftest import needs_data

from auditbudget import db
from auditbudget.content import canonicalize, content_audit
from auditbudget.splits import assign_partitions, calibration_folds, largest_remainder, snap
from auditbudget.utils import DERIVED, MANIFESTS, read_json, sha256_ids


def test_largest_remainder_matches_registered_quotas():
    assert largest_remainder(883) == [574, 177, 132]
    assert largest_remainder(839) == [545, 168, 126]
    assert largest_remainder(793) == [515, 159, 119]
    for n in range(1, 400):
        assert sum(largest_remainder(n)) == n


def test_snap_prefers_nearest_then_earlier():
    cum = np.array([3, 5, 9])  # boundaries 0,3,5,9
    assert snap(cum, 4) == 3  # tie between 3 and 5 -> earlier
    assert snap(cum, 8) == 9
    assert snap(cum, 1, lower=3) == 3


def _synthetic_per_source():
    rows = []
    for k in range(60):
        rows.append((f"s{k:03d}", ["Data2txt", "QA", "Summary"][k % 3], "test" if k < 6 else "train", f"s{k:03d}"))
    df = pd.DataFrame(rows, columns=["source_id", "task_type", "official_split", "component_P90"])
    # duplicate block inside train, and a train source linked to a test source
    df.loc[df.source_id.isin(["s010", "s013", "s016"]), "component_P90"] = "s010"
    df.loc[df.source_id.isin(["s000", "s030"]), "component_P90"] = "s000"
    return df


def test_components_atomic_test_preserved_and_linked_development_purged():
    a, diag = assign_partitions(_synthetic_per_source())
    assert (a[a.official_split == "test"].partition == "test").all() and (a.partition == "test").sum() == 6
    assert a.set_index("source_id").loc["s030", "partition"] == "purged"
    assert a[a.component_id == "s010"].partition.nunique() == 1
    dev = a[a.partition.isin(["fit", "tune", "calibration"])]
    assert (dev.groupby("component_id").partition.nunique() == 1).all()
    assert set(a[a.component_id == "s000"].partition) == {"test", "purged"}
    assert set(a.partition) <= {"fit", "tune", "calibration", "purged", "test"}
    assert diag.sources.sum() == (a.partition.isin(["fit", "tune", "calibration"])).sum()


def test_assignment_is_deterministic_and_row_order_invariant():
    df = _synthetic_per_source()
    a1, _ = assign_partitions(df)
    a2, _ = assign_partitions(df.sample(frac=1, random_state=3))
    m1 = a1.set_index("source_id").partition.sort_index()
    m2 = a2.set_index("source_id").partition.sort_index()
    assert m1.equals(m2)


def test_calibration_folds_keep_components_together():
    df = _synthetic_per_source()
    a, _ = assign_partitions(df)
    folds = calibration_folds(a)
    assert folds.index.is_unique
    joined = a.set_index("source_id").loc[folds.index].assign(fold=folds)
    assert (joined.groupby("component_id").fold.nunique() == 1).all()


def test_near_duplicate_detection_on_synthetic_contexts():
    base = " ".join(f"word{k}" for k in range(120))
    near = base.replace("word60", "changed")  # one token changed -> Jaccard ~ 0.92
    far = " ".join(f"other{k}" for k in range(120))
    short_a, short_b = "Tiny  Context", "tiny context"  # < 50 tokens: exact canonical equality only
    sources = pd.DataFrame({"source_id": ["1", "2", "3", "4", "5"], "task_type": ["Summary"] * 5,
                            "context_text": [base, near, far, short_a, short_b]})
    audit = content_audit(sources, pd.Series({"1": "train", "2": "test", "3": "train", "4": "train", "5": "train"}))
    ps = audit["per_source"].set_index("source_id")
    assert ps.loc["1", "component_P90"] == ps.loc["2", "component_P90"] == "1"
    assert ps.loc["1", "component_P95"] != ps.loc["2", "component_P95"]  # stricter policy does not link them
    assert ps.loc["3", "component_P90"] == "3"
    assert ps.loc["4", "component_EXACT"] == ps.loc["5", "component_EXACT"]
    assert canonicalize("Á  B") == canonicalize("Á b")
    a, _ = assign_partitions(audit["per_source"])
    assert a.set_index("source_id").loc["1", "partition"] == "purged"  # train source linked to official test


def test_sql_separation_flags_injected_violation():
    a, _ = assign_partitions(_synthetic_per_source())
    bad = pd.concat([a, a[a.partition == "fit"].head(1).assign(partition="tune")])
    resp = pd.DataFrame({"response_id": ["1"], "source_id": [a.source_id.iloc[0]]})
    out = db.run_sql(db.connect({"partitions": bad, "responses": resp}), "06_split_separation.sql").set_index("check_name").violations
    assert out["sources in >1 partition"] == 1 and out["components in >1 development partition"] >= 1


@needs_data
def test_real_partitions_match_manifest_and_are_separated():
    a = pd.read_parquet(DERIVED / "partitions.parquet")
    man = read_json(MANIFESTS / "split_manifest.json")
    for p, h in man["membership_hashes"].items():
        assert sha256_ids(a.loc[a.partition == p, "source_id"]) == h
    assert (a.groupby("component_id").partition.nunique() == 1).all()
    assert (a[a.official_split == "test"].partition == "test").all() and (a.partition == "test").sum() == 450
    assert man["counts_sources"]["calibration"] >= 150
    assert not (set(a[a.partition == "fit"].source_id) & set(a[a.partition == "tune"].source_id))


@needs_data
def test_rebuilding_partitions_reproduces_membership():
    comps = pd.read_parquet(DERIVED / "content_components.parquet")
    a, _ = assign_partitions(comps, "component_P90")
    stored = pd.read_parquet(DERIVED / "partitions.parquet").set_index("source_id").partition
    assert a.set_index("source_id").partition.sort_index().equals(stored.sort_index())
