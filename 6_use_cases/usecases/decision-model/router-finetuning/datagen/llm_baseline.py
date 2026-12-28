#!/usr/bin/env python
"""
LLM-as-classifier baseline for the headline routing question.

Motivates *why a decision model at all*: it prompts a chat model (Claude on Bedrock) to
classify each development request into the `workload` taxonomy, then reports accuracy,
latency, and token cost — the numbers to contrast with the fine-tuned 2B decider's
~100 ms / no-per-token-cost / calibrated-confidence.

The LLM returns a bare label (no calibrated probability), so this measures accuracy only;
the decision model's advantage is accuracy AT a trustworthy confidence, plus cost/latency.

Usage:
    pip install -r requirements.txt
    # development.jsonl + workload.json from your datagen run (local path or s3://):
    python llm_baseline.py --data out/v1 --model us.anthropic.claude-sonnet-4-5-20250929-v1:0
    python llm_baseline.py --data s3://<bucket>/decider/datasets/inference_routing/v1 --n 200
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import recordlib as R
from bedrock_client import DEFAULT_GEN_MODEL, DEFAULT_REGION

LOG = logging.getLogger("datagen.llm_baseline")

SYSTEM = ("You are a strict request classifier for an LLM inference gateway. "
          "Answer with EXACTLY ONE option name from the allowed list — no punctuation, "
          "no explanation.")


def _percentile(xs, q):
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, int(round(q * (len(s) - 1))))
    return s[i]


def _resolve_data_dir(data: str) -> str:
    """Local dir -> itself; s3://prefix -> download to ./_baseline_data and return it."""
    if not data.startswith("s3://"):
        return data
    import boto3

    local = "./_baseline_data"
    os.makedirs(local, exist_ok=True)
    s3 = boto3.client("s3")
    bucket, _, prefix = data[len("s3://"):].partition("/")
    for fn in ("development.jsonl", "workload.json"):
        s3.download_file(bucket, f"{prefix.rstrip('/')}/{fn}", os.path.join(local, fn))
    return local


def build_prompt(spec_q: dict, state) -> str:
    opts = spec_q["criteria"]
    lines = "\n".join(f"- {name}: {desc}" for name, desc in opts.items())
    state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    return (f"{spec_q['instructions']}\n\nOptions:\n{lines}\n\n"
            f"Request:\n{state_str}\n\nAnswer with one option name:")


def classify_one(chat, model, spec_q, state):
    opts = list(spec_q["criteria"].keys())
    t0 = time.perf_counter()
    meta = chat.converse_meta(model, SYSTEM, build_prompt(spec_q, state),
                              temperature=0.0, max_tokens=16)
    latency_ms = (time.perf_counter() - t0) * 1000
    raw = meta["text"].strip().strip(".").lower()
    pred = next((o for o in opts if o.lower() == raw), None)
    if pred is None:  # fuzzy fallback: first option mentioned
        pred = next((o for o in opts if o.lower() in raw), opts[0])
    return pred, latency_ms, meta["input_tokens"], meta["output_tokens"]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="dir or s3:// prefix with development.jsonl + workload.json")
    p.add_argument("--model", default=DEFAULT_GEN_MODEL, help="Bedrock model id to use as the classifier")
    p.add_argument("--region", default=DEFAULT_REGION)
    p.add_argument("--question", default="", help="which question (default: the headline choice question)")
    p.add_argument("--n", type=int, default=0, help="limit rows (0 = all)")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--out", default="llm_baseline_report.json")
    args = p.parse_args()

    data_dir = _resolve_data_dir(args.data)
    wl = R.load_spec(os.path.join(data_dir, "workload.json"))
    primary = args.question or R.primary_question(wl)
    spec_q = wl["questions"][primary]
    if spec_q["type"] != "choice":
        raise SystemExit(f"question {primary!r} is {spec_q['type']}, baseline supports 'choice'")

    rows = R.read_jsonl(os.path.join(data_dir, "development.jsonl"))
    if args.n:
        rows = rows[: args.n]
    LOG.info("classifying %d dev rows on '%s' with %s", len(rows), primary, args.model)

    from bedrock_client import BedrockChat
    chat = BedrockChat(region=args.region)

    def run(r):
        gold = r["questions"][primary]["label"]
        pred, lat, it, ot = classify_one(chat, args.model, spec_q, r["state"])
        return {"gold": gold, "pred": pred, "correct": pred == gold,
                "latency_ms": lat, "in_tok": it, "out_tok": ot}

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(ex.map(run, rows))

    n = len(results) or 1
    acc = sum(1 for x in results if x["correct"]) / n
    lats = [x["latency_ms"] for x in results]
    in_tok = sum(x["in_tok"] for x in results)
    out_tok = sum(x["out_tok"] for x in results)

    report = {
        "model": args.model, "question": primary, "n": len(results),
        "accuracy": round(acc, 4),
        "latency_ms": {"p50": round(_percentile(lats, 0.5), 1),
                       "p95": round(_percentile(lats, 0.95), 1),
                       "mean": round(sum(lats) / n, 1)},
        "tokens": {"input": in_tok, "output": out_tok,
                   "input_per_request": round(in_tok / n, 1)},
        "note": ("LLM returns a bare label with no calibrated probability; compare against the "
                 "decider's accuracy AT a trustworthy confidence, ~100 ms, and zero per-token cost."),
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    LOG.info("LLM baseline: accuracy=%.4f  p50=%.0fms  p95=%.0fms  in_tok/req=%.0f",
             acc, report["latency_ms"]["p50"], report["latency_ms"]["p95"],
             report["tokens"]["input_per_request"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
