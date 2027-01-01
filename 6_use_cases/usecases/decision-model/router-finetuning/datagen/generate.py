#!/usr/bin/env python
"""
Standalone data generator for the inference-routing decision model.

Fully decoupled from the training project: it only reads the spec and writes JSONL +
workload.json the training pipeline consumes (via its `prebuilt` data source). It calls
Amazon Bedrock (Converse API) — a frontier generation model for the bulk train pool, and a
stronger model both to label the gold dev/calibration pool and to verify the train labels.
Both are configured via environment variables or flags (see bedrock_client.py); no model is
hard-coded.

Design for credible data:
  * train pool and holdout (dev+calibration) pool are generated SEPARATELY and de-duplicated,
    so held-out rows are genuinely unseen scenarios (no leakage).
  * the holdout pool is labeled by the stronger model (gold), the train pool is verified by
    it (keep rows where generator and verifier agree on the headline workload) — label
    quality without humans.
  * balance is driven per workload class; ~30% of batches are hard negatives / borderline.

Usage:
    pip install -r requirements.txt
    # inspect the prompts without calling Bedrock:
    python generate.py --dry-run
    # a cheap pilot to sanity-check labels, then the full run:
    python generate.py --mode pilot  --out-dir out/pilot
    python generate.py --mode full   --out-dir out/v1 --s3 s3://my-bucket/decider/datasets/inference_routing/v1
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import recordlib as R
from bedrock_client import DEFAULT_GEN_MODEL, DEFAULT_REGION, DEFAULT_VERIFY_MODEL

LOG = logging.getLogger("datagen")


# --------------------------------------------------------------------------- prompts
def _question_brief(spec: dict) -> str:
    lines = []
    for qid, q in spec["questions"].items():
        if q["type"] == "choice":
            opts = ", ".join(f"{k} ({v})" for k, v in q["criteria"].items())
            lines.append(f'- {qid} [choice] -> one of: {opts}')
        elif q["type"] == "noul":
            lines.append(f'- {qid} [true/false]: {q["instructions"]}')
        else:
            levels = "; ".join(f"{i}={d}" for i, d in enumerate(q["criteria"]))
            lines.append(f'- {qid} [score 0..{len(q["criteria"]) - 1}] levels: {levels}')
    return "\n".join(lines)


GEN_SYSTEM = (
    "You generate a labeled dataset for an LLM inference-gateway routing decision model. "
    "You invent realistic inbound requests and label each one strictly by the given rubric. "
    "Output ONLY JSON Lines (one JSON object per line), no prose, no markdown fences."
)


def _labels_skeleton(spec: dict) -> str:
    """The `labels` JSON skeleton, derived from the spec so dropping/adding a question
    propagates to every prompt automatically."""
    parts = []
    for qid, q in spec["questions"].items():
        t = q["type"]
        if t == "choice":
            hint = "one of: " + "|".join(q["criteria"].keys())
        elif t == "noul":
            hint = "true|false"
        else:
            hint = f"0-{len(q['criteria']) - 1}"
        parts.append(f'"{qid}": <{hint}>')
    return "{" + ", ".join(parts) + "}"


def build_gen_prompt(spec: dict, workload: str, domain: str, style: str, shape: str,
                     hard_neg: bool, k: int) -> str:
    shape_rule = (
        "Make it a BORDERLINE / hard-negative case: it should superficially look like a "
        "different workload, but under the rubric it is genuinely '" + workload + "'. "
        "Use realistic ambiguity (e.g. a conceptual question that merely mentions code is "
        "chat not code; a short question over a huge document is rag not chat)."
        if hard_neg else
        "Make it a clear, unambiguous '" + workload + "' request."
    )
    return (
        f"RUBRIC (follow exactly):\n{spec['guidance']}\n\n"
        f"QUESTIONS to label for every record:\n{_question_brief(spec)}\n\n"
        f"STATE SHAPE — each record's `state` is a JSON object with these fields:\n"
        f"{json.dumps(spec['state_shape'], indent=2)}\n"
        f"(context_docs_tokens is a COUNT only — never paste the document text.)\n\n"
        f"TASK: produce exactly {k} records whose correct `workload` label is '{workload}'.\n"
        f"Domain: {domain}. Writing style: {style}. Request shape: {shape}.\n"
        f"{shape_rule}\n"
        f"Vary wording, length, numbers, tools, and context sizes across the {k} records. "
        f"Set attached_tools, declared_max_tokens and context_docs_tokens to values that are "
        f"CONSISTENT with your labels (e.g. long_context=true needs context_docs_tokens > ~8000; "
        f"agent usually has tools; summarize has large context_docs_tokens).\n\n"
        f'Each line MUST be: {{"state": {{"prompt": "...", "attached_tools": [...], '
        f'"declared_max_tokens": <int>, "context_docs_tokens": <int>}}, '
        f'"labels": {_labels_skeleton(spec)}}}'
    )


VERIFY_SYSTEM = (
    "You are a strict labeler for an LLM inference-gateway routing decision model. "
    "Given requests, you assign labels ONLY by the rubric. Output ONLY JSON Lines."
)


def build_verify_prompt(spec: dict, states: list) -> str:
    numbered = "\n".join(f'{i}: {json.dumps(s, ensure_ascii=False)}' for i, s in enumerate(states))
    return (
        f"RUBRIC (follow exactly):\n{spec['guidance']}\n\n"
        "KEY RULES — decide the workload from the METADATA fields, not only from how the prompt "
        "text reads:\n"
        "- `context_docs_tokens` > 0 and the request asks a question answered from that "
        "attached/retrieved context -> `rag`, NOT `chat`, even when the question is short and "
        "reads like a casual chat message (e.g. 'what is the currency of croatia' WITH "
        "context_docs_tokens=800 is `rag`).\n"
        "- `context_docs_tokens` == 0 and a short interactive question -> `chat`.\n"
        "- very large `context_docs_tokens` with an instruction to condense the whole input -> "
        "`summarize` (not `rag`).\n"
        "- writing, completing, editing, translating, or debugging actual source code -> `code`.\n"
        "- a multi-step task that USES the attached tools -> `agent`.\n\n"
        f"QUESTIONS:\n{_question_brief(spec)}\n\n"
        f"Label each of the following {len(states)} requests. For each, output one JSON line:\n"
        f'{{"i": <index>, "labels": {_labels_skeleton(spec)}}}\n\n'
        f"REQUESTS:\n{numbered}"
    )


# --------------------------------------------------------------------------- parsing
_JSON_LINE = re.compile(r"\{.*\}")


def parse_json_objects(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        line = line.strip().strip("`").strip(",")
        if not line.startswith("{"):
            m = _JSON_LINE.search(line)
            if not m:
                continue
            line = m.group(0)
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


# --------------------------------------------------------------------------- concurrency
def _run_concurrent(chat, model, system, prompts, concurrency, temperature):
    """Call chat.converse for each prompt in parallel; '' for any that error."""
    def one(p):
        try:
            return chat.converse(model, system, p, temperature=temperature)
        except Exception as e:  # noqa: BLE001
            LOG.warning("bedrock call failed (%s); skipping this batch", e)
            return ""
    if concurrency <= 1:
        return [one(p) for p in prompts]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(one, prompts))


def _parse_records(spec, texts, seen):
    """Assemble + validate + dedup parsed records from a list of raw model outputs."""
    out = []
    for text in texts:
        for obj in parse_json_objects(text):
            state, labels = obj.get("state"), obj.get("labels")
            if not isinstance(state, dict) or not isinstance(labels, dict):
                continue
            rec = R.assemble_record(spec, state, labels)
            if R.validate_record(rec, spec):
                continue
            key = R.state_key(rec["state"])
            if key in seen:
                continue
            seen.add(key)
            out.append(rec)
    return out


# --------------------------------------------------------------------------- verification
def make_verifier(chat, model, spec, batch, concurrency):
    """Return verify(records) -> (kept_with_verifier_labels, headline_total, headline_agree,
    full_agree). Kept rows carry the VERIFIER's labels (the stronger judge); a row is kept
    only when both models agree on the headline workload — otherwise the state is too
    ambiguous to trust and is dropped."""
    primary = R.primary_question(spec)

    def verify(records):
        if not records:
            return [], 0, 0, 0
        chunks = [records[i:i + batch] for i in range(0, len(records), batch)]
        prompts = [build_verify_prompt(spec, [r["state"] for r in c]) for c in chunks]
        texts = _run_concurrent(chat, model, VERIFY_SYSTEM, prompts, concurrency, 0.0)

        kept, total, head_agree, full_agree = [], 0, 0, 0
        for chunk, text in zip(chunks, texts):
            by_idx = {}
            for obj in parse_json_objects(text):
                if "i" in obj and isinstance(obj.get("labels"), dict):
                    by_idx[int(obj["i"])] = obj["labels"]
            for j, rec in enumerate(chunk):
                total += 1
                vlabels = by_idx.get(j)
                if not vlabels:
                    continue  # no verifier opinion -> drop
                vrec = R.assemble_record(spec, rec["state"], vlabels)
                if R.validate_record(vrec, spec):
                    continue
                gen_l, ver_l = R.labels_of(rec), R.labels_of(vrec)
                if ver_l.get(primary) == gen_l.get(primary):
                    head_agree += 1
                    if ver_l == gen_l:
                        full_agree += 1
                    kept.append(vrec)  # adopt the verifier's labels on all questions
        return kept, total, head_agree, full_agree

    return verify


# --------------------------------------------------------------------------- generation
def generate_until(chat, model, spec, wants, seed, seen, temperature, batch, concurrency,
                   max_rounds, pool_name, verify=None, overask=1.3):
    """Generate until each workload class reaches its target `wants[w]` (or max_rounds).

    Runs batches concurrently and, when `verify` is given, keeps only rows the verifier
    confirms (carrying the verifier's labels). Tops up deficit classes each round, which
    also corrects the post-verification imbalance."""
    rng = random.Random(seed)
    axes = spec["scenario_axes"]
    hard_frac = spec.get("hard_negative_fraction", 0.3)
    primary = R.primary_question(spec)

    pool: list[dict] = []
    counts: dict = defaultdict(int)
    v_total = v_head = v_full = 0

    for rnd in range(max_rounds):
        deficits = {w: wants[w] - counts[w] for w in wants if wants[w] - counts[w] > 0}
        if not deficits:
            break
        tasks = []  # (workload, prompt)
        for w, need in deficits.items():
            n_batches = max(1, math.ceil(need * overask / batch))
            shapes = axes.get("shapes_by_workload", {}).get(w) or axes.get("shapes", [""])
            for _ in range(n_batches):
                prompt = build_gen_prompt(
                    spec, w, rng.choice(axes["domains"]), rng.choice(axes["styles"]),
                    rng.choice(shapes), rng.random() < hard_frac, batch)
                tasks.append((w, prompt))
        texts = _run_concurrent(chat, model, GEN_SYSTEM, [p for _, p in tasks],
                                concurrency, temperature)
        new = _parse_records(spec, texts, seen)
        if verify is not None:
            new, t, h, f = verify(new)
            v_total += t
            v_head += h
            v_full += f
        for rec in new:
            w = R.labels_of(rec).get(primary)
            if w in wants and counts[w] < wants[w]:
                pool.append(rec)
                counts[w] += 1
        LOG.info("[%s] round %d counts=%s", pool_name, rnd, dict(counts))

    stats = {"counts": dict(counts), "total": len(pool)}
    if verify is not None and v_total:
        stats["verify"] = {"checked": v_total,
                           "headline_agreement": round(v_head / v_total, 3),
                           "full_agreement": round(v_full / v_total, 3)}
    LOG.info("[%s] done: %d records %s", pool_name, len(pool), dict(counts))
    return pool, stats


# --------------------------------------------------------------------------- split + io
def split_holdout(records: list[dict], seed: int, calib_frac: float = 0.5) -> tuple:
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * calib_frac)
    return shuffled[:cut], shuffled[cut:]  # (calibration, development)


def _upload(out_dir: str, s3_uri: str) -> None:
    import boto3

    s3 = boto3.client("s3")
    bucket, _, prefix = s3_uri[len("s3://"):].partition("/")
    for fn in os.listdir(out_dir):
        lp = os.path.join(out_dir, fn)
        if os.path.isfile(lp):
            key = f"{prefix.rstrip('/')}/{fn}" if prefix else fn
            s3.upload_file(lp, bucket, key)
            LOG.info("uploaded %s -> s3://%s/%s", fn, bucket, key)


# --------------------------------------------------------------------------- CLI
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", default=os.path.join(os.path.dirname(__file__),
                                                   "spec_inference_routing.json"))
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "out"))
    p.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    p.add_argument("--n-train", type=int, default=0, help="override train count")
    p.add_argument("--n-holdout", type=int, default=0,
                   help="override holdout count (split 50/50 into calibration/development)")
    p.add_argument("--region", default=DEFAULT_REGION)
    p.add_argument("--gen-model", default=DEFAULT_GEN_MODEL, help="bulk/train generator")
    p.add_argument("--verify-model", default=DEFAULT_VERIFY_MODEL,
                   help="gold labeler for the holdout pool AND the train verifier")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--batch", type=int, default=10, help="records requested per generate call")
    p.add_argument("--verify-batch", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=4,
                   help="parallel Bedrock calls (raise if your account quota allows)")
    p.add_argument("--max-rounds", type=int, default=8,
                   help="max generate/top-up rounds per pool to hit class targets")
    p.add_argument("--no-verify", action="store_true", help="skip the train verifier pass")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--s3", default="", help="optional s3://bucket/prefix to upload the dataset")
    p.add_argument("--dry-run", action="store_true",
                   help="print a sample generation + verification prompt and exit (no Bedrock)")
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    spec = R.load_spec(args.spec)

    n_train = args.n_train or (300 if args.mode == "pilot" else 3500)
    n_holdout = args.n_holdout or (200 if args.mode == "pilot" else 1500)

    if args.dry_run:
        print("=" * 80, "\nSAMPLE GENERATION PROMPT (workload=code, hard_negative)\n", "=" * 80)
        print(build_gen_prompt(spec, "code", "software engineering", "terse",
                               "ambiguous/borderline between two workloads", True, 5))
        print("\n", "=" * 80, "\nSAMPLE VERIFY PROMPT\n", "=" * 80)
        sample_state = {"prompt": "What is a closure in JavaScript?", "attached_tools": [],
                        "declared_max_tokens": 256, "context_docs_tokens": 0}
        print(build_verify_prompt(spec, [sample_state]))
        print(f"\n[plan] mode={args.mode} train={n_train} holdout={n_holdout} "
              f"gen={args.gen_model} verify={args.verify_model} region={args.region}")
        return

    from bedrock_client import BedrockChat

    chat = BedrockChat(region=args.region)
    seen: set = set()
    targets = spec["balance_targets"]["workload"]
    wants_train = {w: max(1, round(frac * n_train)) for w, frac in targets.items()}
    wants_holdout = {w: max(1, round(frac * n_holdout)) for w, frac in targets.items()}

    report = {"mode": args.mode, "gen_model": args.gen_model, "verify_model": args.verify_model,
              "region": args.region, "requested": {"train": n_train, "holdout": n_holdout}}

    # 1) train pool — bulk generator, verified (and label-corrected) by the stronger model.
    #    The verifier adopts its own labels and the top-up rounds restore class balance.
    verify = None if args.no_verify else make_verifier(
        chat, args.verify_model, spec, args.verify_batch, args.concurrency)
    train, train_stats = generate_until(
        chat, args.gen_model, spec, wants_train, args.seed, seen, args.temperature,
        args.batch, args.concurrency, args.max_rounds, "train", verify=verify)
    report["train_stats"] = train_stats

    # 2) holdout pool — generated AND labelled by the stronger model (gold), disjoint from
    #    train by the shared `seen` set. No verifier pass (it is already the gold labeler).
    holdout, holdout_stats = generate_until(
        chat, args.verify_model, spec, wants_holdout, args.seed + 1, seen, args.temperature,
        args.batch, args.concurrency, args.max_rounds, "holdout", verify=None)
    report["holdout_stats"] = holdout_stats
    calibration, development = split_holdout(holdout, args.seed)

    # 4) write
    os.makedirs(args.out_dir, exist_ok=True)
    R.write_jsonl(os.path.join(args.out_dir, "train.jsonl"), train)
    R.write_jsonl(os.path.join(args.out_dir, "calibration.jsonl"), calibration)
    R.write_jsonl(os.path.join(args.out_dir, "development.jsonl"), development)
    with open(os.path.join(args.out_dir, "workload.json"), "w") as f:
        json.dump(R.workload_json(spec), f, indent=2)

    report["counts"] = {"train": len(train), "calibration": len(calibration),
                        "development": len(development)}
    report["balance"] = {
        "train": R.balance_report(train, spec),
        "development": R.balance_report(development, spec),
    }
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    LOG.info("dataset written to %s", args.out_dir)
    LOG.info("counts: %s", report["counts"])
    LOG.info("train workload balance: %s", report["balance"]["train"].get("workload"))

    if args.s3:
        _upload(args.out_dir, args.s3)
        LOG.info("uploaded dataset to %s", args.s3)


if __name__ == "__main__":
    main()
