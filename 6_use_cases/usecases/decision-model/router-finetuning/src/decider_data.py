"""
Decision-model data: workload spec -> labelled records -> disjoint splits.

A record is exactly the request the decider serves, plus a `label` on every question
(see references/data-format in the Strands/Kev docs):

    {"state": "<text or object>",
     "questions": {
        "<qid>": {"type": "choice|noul|score",
                  "instructions": "<question text>",
                  "criteria": {name: desc} | [low..high] | {"true":..,"false":..} | null,
                  "label": "<option name> | true/false | <level index from 0>"}}}

The instructions and option names MUST match what production will send: the fine-tune
binds those exact strings.

This module is CPU-only (no model) and deterministic given a seed, so it is unit-tested
on a laptop. Synthetic generation can optionally call an OpenAI-compatible endpoint; with
no endpoint it expands a bundled template bank so the pipeline runs fully offline.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random

LOG = logging.getLogger("decider-job.data")

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")


# ---------------------------------------------------------------------------
# Workload spec
# ---------------------------------------------------------------------------
def load_workload(path: str) -> dict:
    """Load a workload spec. `path` may be absolute, relative to CWD, or a bundled
    name under assets/ (e.g. 'workload.json' -> assets/workload.example.json)."""
    for cand in (path, os.path.join(ASSETS, path),
                 os.path.join(ASSETS, "workload.example.json")):
        if cand and os.path.exists(cand):
            with open(cand) as f:
                wl = json.load(f)
            LOG.info("loaded workload: %s (%d questions)", cand, len(wl.get("questions", {})))
            return wl
    raise FileNotFoundError(f"workload spec not found: {path}")


def question_options(qdef: dict) -> list:
    """The ordered option keys for a question definition (labels live in this space)."""
    t = qdef["type"]
    if t == "choice":
        return list(qdef["criteria"].keys())
    if t == "noul":
        return [False, True]
    if t == "score":
        return list(range(len(qdef["criteria"])))
    raise ValueError(f"unknown question type: {t!r}")


# ---------------------------------------------------------------------------
# Record assembly + validation
# ---------------------------------------------------------------------------
def build_record(state, labels: dict, workload: dict) -> dict:
    """Assemble a full labelled record from a state and a {qid: label} map."""
    questions = {}
    for qid, qdef in workload["questions"].items():
        if qid not in labels:
            continue
        q = {"type": qdef["type"], "instructions": qdef["instructions"]}
        if qdef.get("criteria") is not None:
            q["criteria"] = qdef["criteria"]
        q["label"] = labels[qid]
        questions[qid] = q
    return {"state": state, "questions": questions}


def validate_record(rec: dict, workload: dict) -> list[str]:
    """Return a list of problems with a record (empty = valid)."""
    errs = []
    state = rec.get("state")
    if not state or (isinstance(state, str) and not state.strip()):
        errs.append("empty state")
    if isinstance(state, str) and len(state) > 1400:
        errs.append(f"state too long ({len(state)} chars > 1400)")
    qs = rec.get("questions") or {}
    if not qs:
        errs.append("no questions")
    for qid, q in qs.items():
        spec = workload["questions"].get(qid)
        if not spec:
            errs.append(f"{qid}: not in workload spec")
            continue
        opts = question_options(spec)
        label = q.get("label")
        t = spec["type"]
        if t == "choice" and label not in opts:
            errs.append(f"{qid}: label {label!r} not a valid option {opts}")
        elif t == "noul" and not isinstance(label, bool):
            errs.append(f"{qid}: noul label must be true/false, got {label!r}")
        elif t == "score" and label not in opts:
            errs.append(f"{qid}: score label {label!r} not in 0..{len(opts) - 1}")
    return errs


def primary_question(workload: dict) -> str:
    """The question the headline metrics track (first choice question, else first)."""
    for qid, q in workload["questions"].items():
        if q["type"] == "choice":
            return qid
    return next(iter(workload["questions"]))


# ---------------------------------------------------------------------------
# Synthetic generation
# ---------------------------------------------------------------------------
def generate_records(workload: dict, n: int, seed: int,
                     endpoint: str = "", model: str = "gpt-4.1-mini") -> list[dict]:
    """Build ~n labelled records. Uses an OpenAI-compatible endpoint when `endpoint`
    is set, otherwise expands the workload's bundled template bank deterministically."""
    if endpoint:
        try:
            rows = _generate_via_endpoint(workload, n, seed, endpoint, model)
            if rows:
                return rows
            LOG.warning("endpoint returned no usable rows; falling back to templates.")
        except Exception as e:  # noqa: BLE001
            LOG.warning("endpoint generation failed (%s); falling back to templates.", e)
    return _generate_from_templates(workload, n, seed)


def _generate_from_templates(workload: dict, n: int, seed: int) -> list[dict]:
    """Expand workload['templates'] into n DISTINCT states via deterministic decoration.

    Each template is {state, labels, kind}. `kind` 'hard_negative' marks boundary cases.
    We decorate with openers/closers to vary wording while keeping the label fixed, and
    keep states unique.
    """
    templates = workload.get("templates")
    if not templates:
        raise SystemExit(
            "workload has no inline 'templates' and no --gen-endpoint was given. "
            "Provide a generation endpoint or add template rows to the spec.")

    rng = random.Random(seed)
    openers = workload.get("_openers", [
        "", "Hi, ", "Hello — ", "Quick question: ", "Hey there, ",
        "To whom it may concern, ", "Please help. ", "Urgent: ",
    ])
    closers = workload.get("_closers", [
        "", " Thanks.", " Please advise.", " Appreciate it.",
        " Let me know what to do.", " This is time sensitive.", " -- a loyal customer",
    ])

    out, seen = [], set()
    # round-robin templates so every option/label stays balanced as we scale up
    order = list(range(len(templates)))
    i = 0
    guard = 0
    while len(out) < n and guard < n * 50:
        guard += 1
        t = templates[order[i % len(order)]]
        i += 1
        tid = order[i % len(order)]
        op = rng.choice(openers)
        cl = rng.choice(closers)
        state = f"{op}{t['state']}{cl}".strip()
        key = _state_key(state)
        if key in seen:
            continue
        seen.add(key)
        rec = build_record(state, t["labels"], workload)
        rec["_kind"] = t.get("kind", "positive")
        rec["_template"] = tid  # provenance: lets splits hold out WHOLE templates
        out.append(rec)
    LOG.info("templates -> %d distinct records (requested %d)", len(out), n)
    return out


def _generate_via_endpoint(workload, n, seed, endpoint, model) -> list[dict]:
    """Ask an OpenAI-compatible chat endpoint for balanced JSONL records.

    Minimal, stdlib-only client. Returns [] on any parse trouble so the caller can
    fall back. The prompt is also what `--dry-run` style inspection would show.
    """
    import urllib.request

    api_key = os.environ.get("KEV_GEN_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    prompt = build_generation_prompt(workload, n, seed)
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.9,
    }).encode()
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read())
    text = payload["choices"][0]["message"]["content"]
    rows = []
    for line in text.splitlines():
        line = line.strip().strip("`")
        if not line.startswith("{"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        rec = build_record(raw.get("state"), raw.get("labels", {}), workload)
        if not validate_record(rec, workload):
            rows.append(rec)
    LOG.info("endpoint -> %d valid records", len(rows))
    return rows


def build_generation_prompt(workload: dict, n: int, seed: int) -> str:
    qlines = []
    for qid, q in workload["questions"].items():
        if q["type"] == "choice":
            opts = ", ".join(f"{k} ({v})" for k, v in q["criteria"].items())
            qlines.append(f'- {qid} [choice]: "{q["instructions"]}" options: {opts}')
        elif q["type"] == "noul":
            qlines.append(f'- {qid} [yes/no]: "{q["instructions"]}" label true or false')
        else:
            levels = ", ".join(f"{i}={d}" for i, d in enumerate(q["criteria"]))
            qlines.append(f'- {qid} [score]: "{q["instructions"]}" levels: {levels}')
    return (
        f"You are building a balanced labelled dataset for a {workload.get('domain','routing')} "
        f"decision model. Emit exactly {n} JSON Lines, one object per line, no prose.\n"
        f'Each object: {{"state": <customer message string>, "labels": {{qid: label}}}}.\n'
        f"Questions:\n" + "\n".join(qlines) + "\n"
        f"Labelling rules: {workload.get('guidance','')}\n"
        f"Balance every option roughly equally. Include hard negatives: messages that "
        f"mention money as a charge/refund (billing) but are NOT financial advice, polite "
        f"anger, and short vs long inputs. Vary names, numbers and wording. seed={seed}.")


# ---------------------------------------------------------------------------
# Balance + disjoint splits
# ---------------------------------------------------------------------------
def _state_key(state) -> str:
    s = state if isinstance(state, str) else json.dumps(state, sort_keys=True)
    return hashlib.sha1(s.strip().lower().encode()).hexdigest()


def option_balance(records: list[dict], qid: str) -> dict:
    counts: dict = {}
    for r in records:
        q = r["questions"].get(qid)
        if q is None:
            continue
        counts[q["label"]] = counts.get(q["label"], 0) + 1
    return counts


def check_balance(records: list[dict], workload: dict, min_frac: float = 0.05) -> list[str]:
    """Warn when any option of any question is the gold label < min_frac of the time."""
    warns = []
    for qid, spec in workload["questions"].items():
        counts = option_balance(records, qid)
        total = sum(counts.values()) or 1
        for opt in question_options(spec):
            frac = counts.get(opt, 0) / total
            if frac < min_frac:
                warns.append(f"{qid}: option {opt!r} is only {frac:.1%} of labels "
                             f"(< {min_frac:.0%}); add more or rebalance")
    return warns


def split_grouped(records: list[dict], workload: dict, seed: int,
                  calib_frac: float = 0.15, dev_frac: float = 0.15,
                  min_holdout: int = 40) -> tuple[list, list, list]:
    """Leakage-free split: hold out WHOLE templates (per route) for calibration/dev, so
    those slices contain route phrasings the model never trained on.

    Grouping by `_template` (falling back to the exact state when a record has none)
    prevents the same template's decorated variants from straddling train and eval, which
    would otherwise inflate scores to ~1.0. Stratifying by the primary routing label keeps
    every route represented in every split.
    """
    primary = primary_question(workload)

    # De-duplicate exact states, then bucket into template groups.
    uniq, seen = [], set()
    for r in records:
        k = _state_key(r["state"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)

    groups: dict = {}
    for r in uniq:
        tid = r.get("_template")
        if tid is None:
            tid = _state_key(r["state"])
        groups.setdefault(tid, []).append(r)

    def route_of(group: list[dict]):
        q = group[0]["questions"].get(primary)
        return q["label"] if q else "_none"

    by_route: dict = {}
    for tid, group in groups.items():
        by_route.setdefault(route_of(group), []).append(tid)

    rng = random.Random(seed)
    train, calib, dev = [], [], []
    for route, tids in sorted(by_route.items(), key=lambda kv: str(kv[0])):
        rng.shuffle(tids)
        n_t = len(tids)
        # Hold out whole templates only when a route has enough to spare one to train.
        n_dev = max(1, round(n_t * dev_frac)) if n_t >= 3 else 0
        n_cal = max(1, round(n_t * calib_frac)) if n_t >= 3 else 0
        while n_dev + n_cal >= n_t and (n_dev + n_cal) > 0:
            if n_dev >= n_cal and n_dev > 0:
                n_dev -= 1
            elif n_cal > 0:
                n_cal -= 1
        for tid in tids[:n_dev]:
            dev += groups[tid]
        for tid in tids[n_dev:n_dev + n_cal]:
            calib += groups[tid]
        for tid in tids[n_dev + n_cal:]:
            train += groups[tid]

    rng.shuffle(train)
    rng.shuffle(calib)
    rng.shuffle(dev)
    LOG.info("grouped split (whole templates held out): train=%d calibration=%d development=%d",
             len(train), len(calib), len(dev))
    if len(calib) < min_holdout or len(dev) < min_holdout:
        LOG.warning("calibration=%d / development=%d below min_holdout=%d — add more "
                    "records or templates (or real data) for stable estimates.",
                    len(calib), len(dev), min_holdout)
    return train, calib, dev


def split_by_state(records: list[dict], seed: int,
                   calib_frac: float = 0.15, dev_frac: float = 0.15,
                   min_holdout: int = 40) -> tuple[list, list, list]:
    """Disjoint train / calibration / development, partitioned by STATE so the same
    state never straddles splits (near-duplicates would inflate scores). Drops exact
    state collisions, keeping the first occurrence."""
    uniq, seen = [], set()
    for r in records:
        k = _state_key(r["state"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    dropped = len(records) - len(uniq)
    if dropped:
        LOG.info("dropped %d duplicate-state rows before splitting", dropped)

    rng = random.Random(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_cal = max(min_holdout, int(round(n * calib_frac)))
    n_dev = max(min_holdout, int(round(n * dev_frac)))
    if n_cal + n_dev >= n:
        raise SystemExit(
            f"only {n} distinct states; need > {n_cal + n_dev} to keep >= {min_holdout} "
            f"each in calibration and development. Generate more records.")
    calib = uniq[:n_cal]
    dev = uniq[n_cal:n_cal + n_dev]
    train = uniq[n_cal + n_dev:]
    LOG.info("split: train=%d calibration=%d development=%d", len(train), len(calib), len(dev))
    return train, calib, dev


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------
def write_jsonl(path: str, records: list[dict], drop_private: bool = True) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            if drop_private:
                r = {k: v for k, v in r.items() if not k.startswith("_")}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    LOG.info("wrote %s (%d rows)", path, len(records))


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Serve format  ->  Strands trainer format (training/data/format.py::Example)
#
# The trainer stores ONE (state, question, answer) triple per line, with flat keys:
#   {"kind": "noul|choice|score", "state": ..., "instructions": ...,
#    "options": [[name, desc], ...], "label": <int index>, "task": <qid>}
# Label index conventions (from Example docstring):
#   noul   -> 0 = false, 1 = true           (options order: [false, true])
#   choice -> position in options
#   score  -> level index (position in options, low..high)
# Our on-disk records use the serve format ({state, questions:{...}}); we convert
# just-in-time so one canonical, human-readable format lives on disk.
# ---------------------------------------------------------------------------
def _question_to_example(state, qid: str, q: dict) -> dict:
    kind = q["type"]
    instr = q["instructions"]
    label = q["label"]
    if kind == "choice":
        crit = q["criteria"]  # {name: desc}
        names = list(crit.keys())
        options = [[name, crit[name]] for name in names]
        label_idx = names.index(label)
    elif kind == "noul":
        crit = q.get("criteria") or {}
        options = [["false", crit.get("false")], ["true", crit.get("true")]]
        label_idx = 1 if bool(label) else 0
    elif kind == "score":
        levels = q["criteria"]  # ordered list of level descriptions
        options = [[str(i), desc] for i, desc in enumerate(levels)]
        label_idx = int(label)
    else:
        raise ValueError(f"unknown question type: {kind!r}")
    return {"kind": kind, "state": state, "instructions": instr,
            "options": options, "label": label_idx, "task": qid, "weight": 1.0}


def to_training_examples(records: list[dict]) -> list[dict]:
    """Flatten serve-format records into trainer Example dicts (one per question)."""
    out = []
    for r in records:
        for qid, q in r["questions"].items():
            if "label" not in q:
                continue
            out.append(_question_to_example(r["state"], qid, q))
    return out


def write_training_jsonl(path: str, records: list[dict]) -> str:
    examples = to_training_examples(records)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    LOG.info("wrote %s (%d training examples from %d records)", path, len(examples), len(records))
    return path


def convert_file_to_training(record_path: str) -> str:
    """Convert a serve-format JSONL to a sibling trainer-format file. Returns its path."""
    base, ext = os.path.splitext(record_path)
    out = base + ".examples" + ext
    write_training_jsonl(out, read_jsonl(record_path))
    return out
