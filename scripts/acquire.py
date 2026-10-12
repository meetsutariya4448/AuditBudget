"""A1 acquisition: reuse or download the pinned RAGTruth files, verify SHA-256 pins, capture provenance.

Usage: python scripts/acquire.py [--reuse-from DIR] [--no-network]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from auditbudget.utils import MANIFESTS, RAW, git_blob_sha1, load_config, sha256_file, write_json  # noqa: E402

REPO_API = "https://api.github.com/repos/ParticleMedia/RAGTruth"
TRANSPORT = {
    "response.jsonl": "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl",
    "source_info.jsonl": "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl",
}
LICENSE_URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/LICENSE"


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "AuditBudget-acquire"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def capture_commit_metadata(pins: dict) -> dict:
    """Latest upstream commit touching each file plus the blob IDs at that commit. Supplementary only."""
    out: dict = {"retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    try:
        for name in pins:
            commits = _get_json(f"{REPO_API}/commits?path=dataset/{name}&per_page=10")
            out[name] = {"commit_history": [{"sha": c["sha"], "date": c["commit"]["committer"]["date"], "message": c["commit"]["message"]} for c in commits]}
        latest = {out[n]["commit_history"][0]["sha"] for n in pins}
        if len(latest) == 1:
            sha = latest.pop()
            tree = _get_json(f"{REPO_API}/contents/dataset?ref={sha}")
            blobs = {e["name"]: e["sha"] for e in tree}
            out["latest_data_commit"] = sha
            out["blob_ids_at_latest_data_commit"] = {n: blobs.get(n) for n in pins}
            main = _get_json(f"{REPO_API}/commits/main")
            out["main_head_at_retrieval"] = main["sha"]
            main_tree = _get_json(f"{REPO_API}/contents/dataset?ref={main['sha']}")
            out["blob_ids_at_main_head"] = {e["name"]: e["sha"] for e in main_tree if e["name"] in pins}
        out["status"] = "retrieved"
    except Exception as exc:  # network failures are recorded, never fabricated
        out["status"] = f"not retrieved: {type(exc).__name__}: {exc}"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-from", type=Path, default=None, help="directory holding previously downloaded copies (any names mapped below)")
    ap.add_argument("--no-network", action="store_true")
    args = ap.parse_args()

    protocol = load_config("protocol.json")
    pins = protocol["data"]["files"]
    RAW.mkdir(parents=True, exist_ok=True)
    reuse_names = {"response.jsonl": ["response.jsonl", "rag_response.raw"], "source_info.jsonl": ["source_info.jsonl", "rag_sources.raw"]}
    records = {}
    for name, pin in pins.items():
        dest = RAW / name
        how = "existing local copy"
        if not dest.exists() or sha256_file(dest) != pin["sha256"]:
            src = None
            if args.reuse_from:
                for cand in reuse_names[name]:
                    if (args.reuse_from / cand).exists():
                        src = args.reuse_from / cand
                        break
            if src is not None:
                shutil.copyfile(src, dest)
                how = "copied from earlier verified download (Round-2 research cache)"
            elif not args.no_network:
                urllib.request.urlretrieve(TRANSPORT[name], dest)
                how = f"downloaded from mutable transport URL {TRANSPORT[name]}"
            else:
                raise SystemExit(f"{name}: no valid local copy and network disabled")
        digest = sha256_file(dest)
        size = dest.stat().st_size
        blob = git_blob_sha1(dest)
        ok = digest == pin["sha256"] and size == pin["bytes"] and blob == pin["git_blob_sha1"]
        records[name] = {"path": f"data/raw/{name}", "bytes": size, "sha256": digest, "git_blob_sha1": blob, "acquisition": how,
                         "pinned_sha256": pin["sha256"], "pinned_bytes": pin["bytes"], "pinned_git_blob_sha1": pin["git_blob_sha1"], "matches_pins": ok}
        if not ok:
            write_json(MANIFESTS / "data_manifest.json", {"status": "FAILED_HASH_PIN", "files": records})
            raise SystemExit(f"{name}: bytes do not match the SHA-256 pin; stop (declare a version deviation before training)")

    lic = RAW / "RAGTruth_LICENSE.txt"
    if not lic.exists() and not args.no_network:
        urllib.request.urlretrieve(LICENSE_URL, lic)
    provenance = {"status": "skipped (no network)"} if args.no_network else capture_commit_metadata(pins)
    if provenance.get("status") == "retrieved":
        provenance["blob_match_latest_data_commit"] = all(provenance["blob_ids_at_latest_data_commit"][n] == records[n]["git_blob_sha1"] for n in pins)
        provenance["blob_match_main_head"] = all(provenance["blob_ids_at_main_head"].get(n) == records[n]["git_blob_sha1"] for n in pins)

    manifest = {
        "status": "PASS",
        "verified_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "repository": "https://github.com/ParticleMedia/RAGTruth",
        "license": {"file": "data/raw/RAGTruth_LICENSE.txt", "sha256": sha256_file(lic) if lic.exists() else None, "spdx": "MIT"},
        "files": records,
        "upstream_provenance": provenance,
        "rule": "SHA-256 pins are authoritative; commit metadata is supplementary provenance.",
    }
    write_json(MANIFESTS / "data_manifest.json", manifest)
    print(json.dumps({n: {"sha256_ok": r["matches_pins"], "how": r["acquisition"]} for n, r in records.items()}, indent=1))
    print("upstream:", provenance.get("status"), provenance.get("latest_data_commit"), provenance.get("blob_match_latest_data_commit"), provenance.get("blob_match_main_head"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
