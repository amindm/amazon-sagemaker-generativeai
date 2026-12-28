"""
Self-contained record helpers for the data-generation tool.

Deliberately independent of the training project's `src/` so data generation and model
training stay decoupled. Produces the canonical serve-format record the training pipeline
consumes:

    {"state": {...} | "<text>",
     "questions": {qid: {type, instructions, criteria?, label}}}
"""
from __future__ import annotations

import hashlib
import json
import logging

LOG = logging.getLogger("datagen.records")


def load_spec(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def question_options(qdef: dict):
    t = qdef["type"]
    if t == "choice":
        return list(qdef["criteria"].keys())
    if t == "noul":
        return [False, True]
    if t == "score":
        return list(range(len(qdef["criteria"])))
    raise ValueError(f"unknown question type: {t!r}")


def primary_question(spec: dict) -> str:
    for qid, q in spec["questions"].items():
        if q["type"] == "choice":
            return qid
    return next(iter(spec["questions"]))


def _coerce_label(qdef: dict, raw):
    """Normalise a model-emitted label to the canonical type for the question."""
    t = qdef["type"]
    if t == "noul":
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in ("true", "1", "yes", "y")
    if t == "score":
        return int(raw)
    return raw  # choice: option name string


def assemble_record(spec: dict, state, labels: dict) -> dict:
    """Build a full serve-format record from a state and a {qid: label} map."""
    questions = {}
    for qid, qdef in spec["questions"].items():
        if qid not in labels or labels[qid] is None:
            continue
        q = {"type": qdef["type"], "instructions": qdef["instructions"]}
        if qdef.get("criteria") is not None:
            q["criteria"] = qdef["criteria"]
        q["label"] = _coerce_label(qdef, labels[qid])
        questions[qid] = q
    return {"state": state, "questions": questions}


def labels_of(record: dict) -> dict:
    return {qid: q["label"] for qid, q in record["questions"].items()}


def validate_record(record: dict, spec: dict) -> list[str]:
    errs = []
    state = record.get("state")
    if state is None or (isinstance(state, str) and not state.strip()):
        errs.append("empty state")
    if isinstance(state, dict) and not str(state.get("prompt", "")).strip():
        errs.append("state.prompt empty")
    qs = record.get("questions") or {}
    if not qs:
        errs.append("no questions")
    for qid, spec_q in spec["questions"].items():
        q = qs.get(qid)
        if q is None:
            errs.append(f"{qid}: missing")
            continue
        opts = question_options(spec_q)
        label = q.get("label")
        t = spec_q["type"]
        if t == "choice" and label not in opts:
            errs.append(f"{qid}: label {label!r} not in {opts}")
        elif t == "noul" and not isinstance(label, bool):
            errs.append(f"{qid}: noul label must be bool, got {label!r}")
        elif t == "score" and label not in opts:
            errs.append(f"{qid}: score label {label!r} not in 0..{len(opts) - 1}")
    return errs


def state_key(state) -> str:
    s = state if isinstance(state, str) else json.dumps(state, sort_keys=True)
    return hashlib.sha1(s.strip().lower().encode()).hexdigest()


def dedup(records: list[dict], seen: set | None = None) -> list[dict]:
    seen = seen if seen is not None else set()
    out = []
    for r in records:
        k = state_key(r["state"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def option_balance(records: list[dict], qid: str) -> dict:
    counts: dict = {}
    for r in records:
        q = r["questions"].get(qid)
        if q is not None:
            counts[q["label"]] = counts.get(q["label"], 0) + 1
    return counts


def balance_report(records: list[dict], spec: dict) -> dict:
    rep = {}
    for qid, q in spec["questions"].items():
        rep[qid] = option_balance(records, qid)
    return rep


def workload_json(spec: dict) -> dict:
    """The questions block the training pipeline loads as its workload.json."""
    return {"domain": spec.get("domain", spec.get("name", "")),
            "questions": spec["questions"]}


def write_jsonl(path: str, records: list[dict]) -> None:
    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            clean = {k: v for k, v in r.items() if not k.startswith("_")}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")
    LOG.info("wrote %s (%d rows)", path, len(records))


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
