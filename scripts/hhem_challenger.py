"""Optional A6 challenger: HHEM-2.1-Open scoring with pinned revisions (run with .venv-hhem/bin/python).

The Hugging Face custom code (modeling_hhem_v2.py at revision de9a5e6) was inspected and is reimplemented locally
instead of executed with trust_remote_code: T5ForTokenClassification built from the pinned google/flan-t5-base
config, HHEM safetensors weights (keys prefixed 't5.'), the published prompt template, and softmax of the
first-position logits; class 1 = 'consistent' (support). Violation score = 1 - support.

Subcommands:
  preflight        50 deterministic development responses (17/17/16 by task, generator rotation, typical + long inputs)
  score PARTS      score feature-view rows of the given partitions (comma list: tune,calibration | test)
No reference labels are read by this script.
"""
from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HHEM_DIR = ROOT / "hf_cache" / "hhem"
FLAN_DIR = ROOT / "hf_cache" / "flan-t5-base"
PINS = {
    "hhem_repo": "vectara/hallucination_evaluation_model", "hhem_revision": "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8",
    "hhem_weights_sha256": "634de18a38cf1e991c1acd0f7a9e0d30f7ea187fba42bb4798f862d3edd31e72",
    "hhem_modeling_code_sha256": "f1fcfd46e85eef7b941efdcc854ad33e914d328126e28206ca965154e64da262",
    "hhem_config_code_sha256": "ec57fe344e3104d0d4a99b13d893529aac1e2bd69e83c2814235baf37cdcacc7",
    "foundation_repo": "google/flan-t5-base", "foundation_revision": "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
    "foundation_config_sha256": "7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940",
    "tokenizer_json_sha256": "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    "license": "Apache-2.0 (HHEM card and flan-t5-base card at the pinned revisions)",
}
PROMPT = "<pad> Determine if the hypothesis is true given the premise?\n\nPremise: {text1}\n\nHypothesis: {text2}"
TOKEN_CAP = 4096
THREADS = 8
TASKS = ("Data2txt", "QA", "Summary")
GENERATORS = ("gpt-4-0613", "gpt-3.5-turbo-0613", "mistral-7B-instruct", "llama-2-7b-chat", "llama-2-13b-chat", "llama-2-70b-chat")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_pins() -> dict:
    got = {"hhem_weights_sha256": sha256(HHEM_DIR / "model.safetensors"), "hhem_modeling_code_sha256": sha256(HHEM_DIR / "modeling_hhem_v2.py"),
           "hhem_config_code_sha256": sha256(HHEM_DIR / "configuration_hhem_v2.py"), "foundation_config_sha256": sha256(FLAN_DIR / "config.json"),
           "tokenizer_json_sha256": sha256(FLAN_DIR / "tokenizer.json")}
    bad = {k: v for k, v in got.items() if v != PINS[k]}
    if bad:
        raise SystemExit(f"pinned file mismatch: {bad}")
    return got


class RSSPeak:
    def __init__(self):
        self.p = psutil.Process()
        self.peak = self.p.memory_info().rss
        self._stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.p.memory_info().rss)
            self._stop.wait(0.05)

    def stop(self):
        self._stop.set()
        self.t.join()
        return max(self.peak, self.p.memory_info().rss)


class HHEM:
    def __init__(self):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, T5Config, T5ForTokenClassification

        torch.set_num_threads(THREADS)
        self.torch = torch
        cfg = T5Config.from_pretrained(str(FLAN_DIR))
        self.model = T5ForTokenClassification(cfg)
        state = {k[len("t5."):]: v for k, v in load_file(str(HHEM_DIR / "model.safetensors")).items() if k.startswith("t5.")}
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        self.missing, self.unexpected = list(missing), list(unexpected)
        tied = (self.model.transformer.encoder.embed_tokens.weight.data_ptr() == self.model.transformer.shared.weight.data_ptr()
                and torch.equal(self.model.transformer.encoder.embed_tokens.weight, state["transformer.shared.weight"]))
        if self.unexpected or [k for k in self.missing if k != "transformer.encoder.embed_tokens.weight"] or not tied:
            raise SystemExit(f"weight mismatch: missing={self.missing[:5]} unexpected={self.unexpected[:5]} tied={tied}")
        self.model.eval()
        self.tok = AutoTokenizer.from_pretrained(str(FLAN_DIR))
        self.prefix_ids = self.tok(PROMPT.split("{text1}")[0], add_special_tokens=False).input_ids

    def build(self, premise: str, hypothesis: str) -> tuple[list[int], dict]:
        """Token IDs for the full prompt; if over the cap, keep the whole response and head/tail of the premise."""
        full = self.tok(PROMPT.format(text1=premise, text2=hypothesis)).input_ids
        info = {"tokens_full": len(full), "truncated": False, "tokens_used": len(full), "premise_tokens_dropped": 0}
        if len(full) <= TOKEN_CAP:
            return full, info
        p_ids = self.tok(premise, add_special_tokens=False).input_ids
        skeleton = self.tok(PROMPT.format(text1="", text2=hypothesis)).input_ids
        budget = TOKEN_CAP - len(skeleton)
        if budget < 64:
            info.update(response_exceeds_cap=True)
            return [], info
        head, tail = budget // 2, budget - budget // 2
        kept = self.tok.decode(p_ids[:head]) + " ... " + self.tok.decode(p_ids[-tail:])
        ids = self.tok(PROMPT.format(text1=kept, text2=hypothesis)).input_ids[:TOKEN_CAP]
        info.update(truncated=True, tokens_used=len(ids), premise_tokens_dropped=len(p_ids) - budget)
        return ids, info

    def support(self, ids: list[int]) -> float:
        t = self.torch
        with t.no_grad():
            x = t.tensor([ids])
            logits = self.model(input_ids=x, attention_mask=t.ones_like(x)).logits[:, 0, :]
            return float(t.softmax(logits, dim=-1)[0, 1])


def load_rows(partitions: list[str]) -> pd.DataFrame:
    fv = pd.read_parquet(ROOT / "data" / "derived" / "features" / "input_view.parquet",
                         columns=["response_id", "source_id", "task_type", "model", "context_text", "response_text"])
    parts = pd.read_parquet(ROOT / "data" / "derived" / "partitions.parquet", columns=["source_id", "partition", "official_split"])
    fv = fv.merge(parts, on="source_id")
    return fv[fv.partition.isin(partitions)].reset_index(drop=True)


def preflight_sample(dev: pd.DataFrame) -> pd.DataFrame:
    alloc = {"Data2txt": 17, "QA": 17, "Summary": 16}
    picks = []
    for task, k in alloc.items():
        d = dev[dev.task_type == task]
        src = d.drop_duplicates("source_id").assign(clen=lambda x: x.context_text.str.len(),
                                                     key=lambda x: x.source_id.map(lambda s: hashlib.sha256(("AuditBudget-hhem-preflight" + s).encode()).hexdigest()))
        longest = src.sort_values(["clen", "key"], ascending=[False, True]).head(4).source_id.tolist()
        typical = [s for s in src.sort_values("key").source_id if s not in longest][: k - len(longest)]
        for j, sid in enumerate(typical + longest):
            gen = GENERATORS[(len(picks) + j) % 6]
            picks.append(d[(d.source_id == sid) & (d.model == gen)].iloc[0])
    return pd.DataFrame(picks).reset_index(drop=True)


def cmd_preflight() -> None:
    rss0 = psutil.Process().memory_info().rss
    mon = RSSPeak()
    pins = verify_pins()
    t0 = time.perf_counter()
    m = HHEM()
    cold = time.perf_counter() - t0
    # synthetic direction checks (support should be high for entailed, low for contradicted/unsupported)
    synth = [("The capital of France is Berlin.", "The capital of France is Paris.", "unsupported"),
             ("I am in California", "I am in United States.", "supported"),
             ("I am in United States", "I am in California.", "unsupported"),
             ("The museum opened in 1998 and has three floors.", "The museum opened in 1998.", "supported"),
             ("The museum opened in 1998 and has three floors.", "The museum opened in 2004.", "unsupported")]
    synth_rows = [{"premise": p, "hypothesis": h, "expected": e, "support": m.support(m.build(p, h)[0])} for p, h, e in synth]
    dev = load_rows(["tune", "calibration"])
    sample = preflight_sample(dev)
    rows = []
    for r in sample.itertuples():
        ids, info = m.build(r.context_text, r.response_text)
        t1 = time.perf_counter()
        s1 = m.support(ids) if ids else float("nan")
        el = time.perf_counter() - t1
        s2 = m.support(ids) if ids else float("nan")
        rows.append({"task_type": r.task_type, "model": r.model, **info, "seconds": el, "support": s1, "repeat_abs_diff": abs(s1 - s2)})
    pf = pd.DataFrame(rows)
    peak = mon.stop()
    # projection: fit seconds ~ a + b*tokens + c*tokens^2 on warm timings; apply to all 17,790 token counts
    t0 = time.perf_counter()
    allfv = pd.read_parquet(ROOT / "data" / "derived" / "features" / "input_view.parquet", columns=["context_text", "response_text"])
    toks = np.array([min(len(m.tok(PROMPT.format(text1=c, text2=h)).input_ids), TOKEN_CAP) for c, h in zip(allfv.context_text, allfv.response_text)])
    tok_seconds = time.perf_counter() - t0
    X = np.column_stack([np.ones(len(pf)), pf.tokens_used, pf.tokens_used.astype(float) ** 2])
    coef, *_ = np.linalg.lstsq(X, pf.seconds.to_numpy(), rcond=None)
    pred_all = np.column_stack([np.ones(len(toks)), toks, toks.astype(float) ** 2]) @ coef
    resid_ratio = float(np.quantile(pf.seconds / np.maximum(X @ coef, 1e-3), 0.9))
    projected_hours = float(np.maximum(pred_all, 0).sum() * max(resid_ratio, 1.0) / 3600 + cold / 3600)
    extra_gib = (peak - rss0) / 2**30
    synth_ok = all((r["support"] > 0.5) == (r["expected"] == "supported") for r in synth_rows)
    out = {
        "stage": "A6 preflight", "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "pins": PINS, "pin_verification": pins, "environment": {"python": platform.python_version(), "torch": m.torch.__version__,
        "transformers": __import__("transformers").__version__, "threads": THREADS, "device": "cpu", "dtype": "float32", "batch_size": 1},
        "implementation": "local reimplementation of inspected custom code; trust_remote_code not used",
        "missing_keys_not_loaded": m.missing, "missing_keys_note": "encoder.embed_tokens is tied to (the same tensor as) the loaded transformer.shared.weight; verified at load",
        "cold_start_seconds": round(cold, 2), "synthetic_direction_checks": synth_rows, "synthetic_direction_ok": synth_ok,
        "n_preflight": len(pf), "task_allocation": pf.task_type.value_counts().to_dict(), "generator_allocation": pf.model.value_counts().to_dict(),
        "warm_seconds": {"mean": float(pf.seconds.mean()), "p50": float(pf.seconds.median()), "p90": float(pf.seconds.quantile(0.9)), "max": float(pf.seconds.max())},
        "tokens_used": {"mean": float(pf.tokens_used.mean()), "max": int(pf.tokens_used.max())},
        "preflight_truncated": int(pf.truncated.sum()), "support_bounds": [float(pf.support.min()), float(pf.support.max())],
        "repeatability_max_abs_diff": float(pf.repeat_abs_diff.max()),
        "all_corpus_token_counts": {"n": int(len(toks)), "mean": float(toks.mean()), "p90": float(np.quantile(toks, 0.9)), "max_after_cap": int(toks.max()),
                                    "at_cap_count": int((toks >= TOKEN_CAP).sum()), "tokenization_seconds": round(tok_seconds, 1)},
        "timing_model": {"coef_intercept_linear_quadratic": coef.tolist(), "p90_residual_ratio_multiplier": resid_ratio},
        "projected_all_17790_hours": round(projected_hours, 3),
        "baseline_rss_gib": round(rss0 / 2**30, 3), "peak_rss_gib": round(peak / 2**30, 3), "additional_rss_gib": round(extra_gib, 3),
        "limits": {"additional_rss_gib": 8, "projected_hours": 6},
    }
    out["gate_pass"] = bool(synth_ok and extra_gib <= 8 and projected_hours <= 6 and out["repeatability_max_abs_diff"] < 1e-6
                            and 0 <= out["support_bounds"][0] and out["support_bounds"][1] <= 1)
    (ROOT / "evidence").mkdir(exist_ok=True)
    (ROOT / "evidence" / "challenger_preflight.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ["cold_start_seconds", "synthetic_direction_ok", "warm_seconds", "projected_all_17790_hours",
                                          "additional_rss_gib", "repeatability_max_abs_diff", "preflight_truncated", "all_corpus_token_counts", "gate_pass"]}, indent=1))


def cmd_score(partitions: list[str]) -> None:
    if "test" in partitions and not (ROOT / "manifests" / "lock_manifest.json").exists():
        raise SystemExit("official-test scoring is allowed only after the committed lock (A7)")
    verify_pins()
    rows_df = load_rows(partitions)
    m = HHEM()
    out_path = ROOT / "artifacts" / "predictions" / f"hhem_scores_{'_'.join(partitions)}.parquet"
    done = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame(columns=["response_id"])
    todo = rows_df[~rows_df.response_id.isin(set(done.response_id))]
    recs = done.to_dict(orient="records")
    t0 = time.perf_counter()
    for k, r in enumerate(todo.itertuples(), 1):
        ids, info = m.build(r.context_text, r.response_text)
        s = m.support(ids) if ids else float("nan")
        recs.append({"response_id": r.response_id, "source_id": r.source_id, "partition": r.partition, "support": s,
                     "violation_score": 1 - s, "tokens_used": info["tokens_used"], "truncated": info["truncated"],
                     "premise_tokens_dropped": info["premise_tokens_dropped"]})
        if k % 250 == 0 or k == len(todo):
            pd.DataFrame(recs).to_parquet(out_path, index=False)
            el = time.perf_counter() - t0
            print(f"{k}/{len(todo)} scored, {el/60:.1f} min, eta {el/k*(len(todo)-k)/60:.1f} min", flush=True)
    meta = {"partitions": partitions, "rows": len(recs), "pins": PINS, "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "scores_sha256": sha256(out_path), "wall_minutes_this_run": round((time.perf_counter() - t0) / 60, 2)}
    (ROOT / "evidence" / f"challenger_scoring_{'_'.join(partitions)}.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["preflight", "score"])
    ap.add_argument("partitions", nargs="?", default="tune,calibration")
    a = ap.parse_args()
    if a.cmd == "preflight":
        cmd_preflight()
    else:
        cmd_score(a.partitions.split(","))
    sys.exit(0)
