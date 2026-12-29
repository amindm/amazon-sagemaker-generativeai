"""Self-contained evaluation for the logit-KD example — approach-independent.

Compares the two logit-KD approaches (A live-teacher vs B precomputed top-k) on the
appliance verdict task. Nothing here is specific to either approach or to SeqKD; it is
plumbing:
  - extract_verdict: pull good_fit/partial_fit/poor_fit from free-text model output
  - verdict_metrics: overall + per-class accuracy and a confusion table vs references
  - persist_result / load_results: one JSON record per arm under results/, for Compare

The deploy + endpoint-scoring functions live in kd_serve.py (they depend on the
SageMaker serving SDK); this module is pure/offline and unit-testable without AWS.
"""
import glob
import json
import os
import re
from collections import Counter, defaultdict

VERDICTS = ("good_fit", "partial_fit", "poor_fit")
# v2 data commits the verdict in an explicit <verdict>…</verdict> tag emitted LAST (see stage-2
# TEACHER_SYS / root P-13). That is the ONLY thing we parse — no positional/free-text recovery.
# This is deliberate: the whole point of the tag is to retire the brittle marker/prose parsing, so
# there is no v1 fallback. An output with no <verdict> tag is unparseable (None) — the honest result.
_CLASS = r"(good|partial|poor)[\s_\-]*fit"

# A reasoning scratchpad (Qwen <think>, GPT-OSS <reasoning>, Harmony analysis channel) is internal
# reasoning, never the answer. It is stripped before extraction (see _strip_think ->
# bedrock.strip_reasoning) so a verdict-like token INSIDE it can't be mistaken for the committed one.

# The committed verdict: the LAST <verdict>…</verdict> tag. Tolerant only of case/whitespace and a
# label separator drift INSIDE the tag ("<verdict> Good Fit </verdict>"); nothing else.
_VERDICT_TAG_RE = re.compile(r"<\s*verdict\s*>\s*" + _CLASS + r"\s*<\s*/\s*verdict\s*>",
                             re.IGNORECASE)


# ============================================================================================
# Canonical JUDGE layer (shared across ALL stages/techniques).
# The judge prompt is tied to the JUDGE, not to the technique: define it ONCE here and every
# stage imports it, so a judge-model swap or a rubric edit happens in exactly one place and no
# stage can drift. teacher.py re-exports these for back-compat with existing stage-2 imports.
#
# Two distinct judging jobs:
#   * VERDICT judge  (VERDICT_JUDGE_SYS / VERDICT_JUDGE_MODEL_ID): decides the CORRECT verdict for
#     itself from record+need (never shown a candidate answer) — the independent correctness arbiter.
#   * QUALITY judge  (QUALITY_JUDGE_SYS / JUDGE_MODEL_ID): scores a produced answer's reasoning
#     quality (grounding/calibration/coverage/…) + extracts its verdict + evidence arrays.
# Route calls through bedrock.judge_chat(<model_id>, ...), which dispatches to the right chat fn
# by model family (GPT / Claude / Qwen) — so the judge is swappable by changing only the id.
# ============================================================================================
VERDICT_JUDGE_MODEL_ID = "global.openai.gpt-6-sol"           # verdict-CORRECTNESS arbiter (S2-10)
# ONE judge for the whole project (2026-11-10): reasoning QUALITY is graded by the same GPT model that
# arbitrates verdict correctness, so no score mixes judge families.
JUDGE_MODEL_ID = VERDICT_JUDGE_MODEL_ID                       # reasoning-QUALITY judge

# Below this many non-verdict, non-<think> chars, an answer shows no real reasoning -> the
# reasoning axes are deterministically floored to 1 (see judge_answers).
_MIN_REASONING_CHARS = 40

# Independent verdict-correctness arbiter (S2-08/S2-09/S2-10). Decides the verdict ITSELF; carries
# the APPLICABILITY-FIRST clause (S2-10) so an inapplicable constraint is neither gap nor match.
VERDICT_JUDGE_SYS = (
    "You are an expert shopping advisor acting as a strict grader. Given a product's attributes "
    "and a shopper's need, decide the correct fit verdict using this rubric: good_fit iff every "
    "MUST-HAVE the shopper stated is satisfied by a stated attribute (a missing NICE-TO-HAVE does "
    "not change it); poor_fit iff a MUST-HAVE is contradicted by a stated value; partial_fit ONLY "
    "when a decision-critical must-have is genuinely unstated/unconfirmable, two must-haves "
    "conflict, or it is a true toss-up. Weigh only what the record states; do not assume typical "
    "values. APPLICABILITY FIRST: a constraint that cannot apply to this product's category (for "
    "example an electrical-draw, wattage, noise, or energy-efficiency requirement placed on a "
    "passive, non-powered item such as a door knob, water filter, shelf, bin, or bulb) is NOT a "
    "gap and NOT a match — EXCLUDE it from the decision entirely; do not hedge on it. Only a "
    "constraint that genuinely APPLIES to the category and is unstated counts as a real gap. Do "
    "not confuse 'inapplicable' with 'unstated'. "
    'Reply with ONLY this JSON: {"verdict":"good_fit|partial_fit|poor_fit"}.'
)

# Reasoning-QUALITY judge: scores a produced answer and returns per-axis scores + evidence arrays
# + the answer's extracted verdict. Emits the exact keys the eval harnesses consume (verdict,
# groundedness, completeness, calibration, reasoning_quality, invented_claims, unaddressed_needs,
# unsupported_inferences, notes). Carries the same APPLICABILITY-FIRST discipline (S2-10) in its
# calibration axis so an inapplicable need-component is NOT scored as an unfilled gap.
QUALITY_JUDGE_SYS = (
    "You are scoring a product-fit answer against the product attributes shown in the prompt. "
    "Return ONLY JSON with these keys:\n"
    "  verdict: one of good_fit, partial_fit, poor_fit, extracted from the answer "
    "(use null if the answer states no clear verdict).\n"
    "  groundedness: 1-5. Does every factual claim trace to an attribute actually present in "
    "the product record? Penalise a claim ONLY when it asserts, AS FACT, a specific figure or "
    "feature the record does not contain, or contradicts a stated value. Do NOT penalise: (a) "
    "qualitative INTERPRETATION of a value the record DOES state (e.g. reading a stated 44 dB as "
    "'moderate' or 'quiet' is fair interpretation, not invention); (b) an inference the answer "
    "itself clearly marks as an inference/assumption rather than asserting as fact; (c) sound, "
    "uncontroversial domain facts (e.g. a 115V appliance runs on a standard outlet). Reserve low "
    "scores for genuine fabrication of unstated specifics. 5 = every claim grounded or fairly "
    "interpreted; 1 = fabricates specific unstated figures/features and presents them as fact.\n"
    "  invented_claims: array of SPECIFIC unstated figures/features asserted AS FACT (not "
    "interpretations of stated values, and not inferences the answer explicitly hedges).\n"
    "  completeness: 1-5. Does the chain weigh each APPLICABLE component of the stated need against "
    "a specific attribute?\n"
    "  unaddressed_needs: array of need components the answer never weighed.\n"
    "  calibration: 1-5. When the record is silent on an APPLICABLE part of the need, does the "
    "answer say so explicitly rather than substituting what products of this type typically do? "
    "APPLICABILITY FIRST: a constraint that cannot apply to this product's category (e.g. an "
    "electrical/wattage/noise/energy requirement on a passive item like a door knob, water filter, "
    "shelf, bin, or bulb) is NOT a gap — do not penalise the answer for 'not addressing' it. "
    "Score 1 for a plausible-sounding guess presented as fact; 5 if every genuine gap is named. "
    "Score 5 if the record covers the whole need.\n"
    "  unsupported_inferences: array of category- or brand-level generalizations asserted AS FACT "
    "about THIS product that the record does not support (e.g. 'this brand is reliable'). Do NOT "
    "list sound domain reasoning or inferences the answer explicitly flags as assumptions — "
    "connecting a STATED attribute to its real-world implication is good reasoning, not a bluff.\n"
    "  reasoning_quality: 1-5 overall.\n"
    "  notes: one short sentence naming the main weakness.\n"
    "NO-REASONING RULE (critical): the answer is graded on the REASONING it shows, not on the "
    "verdict alone. If the answer gives a verdict with little or no supporting reasoning — e.g. it "
    "is just the verdict tag, a bare label, or a one-liner that does not tie the decision to the "
    "product's attributes — score groundedness, completeness, calibration, and reasoning_quality "
    "all = 1. An unjustified or unexplained verdict is the WORST reasoning, not a neutral or "
    "average one; never award mid-range scores for the mere absence of errors when there is also "
    "an absence of reasoning. Thin/partial reasoning scores low (1-2) in proportion to how little "
    "of the need it actually works through."
)

JUDGE_AXES = ["grounding", "calibration", "coverage", "consistency", "usefulness"]


def _canon(word):
    """Normalize a captured class word ('good'/'partial'/'poor') to canonical '<class>_fit'."""
    return f"{word.lower()}_fit"


def _strip_think(text):
    """Remove reasoning scratchpads — Qwen <think>, GPT-OSS <reasoning>, raw Harmony analysis
    channel — via the ONE shared stripper (bedrock.strip_reasoning) so parsing matches training."""
    from bedrock import strip_reasoning   # sibling shared module; no AWS import at module level
    return strip_reasoning(text)


def extract_verdict(text):
    """Return the model's committed verdict as canonical good_fit/partial_fit/poor_fit, or None.

    ONLY the explicit <verdict>…</verdict> tag counts (the last one, if several). <think> blocks
    are stripped first so a verdict-like token inside internal reasoning is never read. No free-text
    / positional fallback — an output without a well-formed verdict tag is unparseable (None)."""
    if not text:
        return None
    tag = _VERDICT_TAG_RE.findall(_strip_think(text))
    return _canon(tag[-1]) if tag else None


def split_verdict(text):
    """Separate a trace into (reasoning_text, verdict) so the REASONING can be scored on its own.

    Returns:
      reasoning_text: the trace with the <think> scratchpad AND the <verdict> tag removed (trailing
                      whitespace stripped). This is what a reasoning-quality judge grades — it must
                      not see the label, so the score reflects the reasoning, not the verdict.
      verdict:        the canonical good_fit/partial_fit/poor_fit, or None.

    The split is exact and unambiguous: reasoning is everything between the (stripped) think block
    and the final <verdict> tag.
    """
    if not text:
        return "", None
    body = _strip_think(text)
    verdict = extract_verdict(body)
    reasoning = _VERDICT_TAG_RE.sub("", body).rstrip()
    return reasoning, verdict


def verdict_metrics(preds, refs):
    """Compute accuracy metrics for predicted vs reference verdicts.

    preds, refs: equal-length lists; a pred of None counts as unparseable (wrong).
    Returns overall accuracy, per-class accuracy (recall per reference class),
    counts, and a confusion table {ref: {pred: n}}.
    """
    assert len(preds) == len(refs), "preds/refs length mismatch"
    n = len(refs)
    correct = sum(1 for p, r in zip(preds, refs) if p == r)
    unparseable = sum(1 for p in preds if p is None)

    per_class = {}
    confusion = {rv: defaultdict(int) for rv in VERDICTS}
    ref_counts = Counter(refs)
    for p, r in zip(preds, refs):
        if r in confusion:
            confusion[r][p if p in VERDICTS else "unparseable"] += 1
    for rv in VERDICTS:
        denom = ref_counts.get(rv, 0)
        hits = confusion[rv].get(rv, 0)
        per_class[rv] = (hits / denom) if denom else None

    return {
        "n": n,
        "accuracy": correct / n if n else None,
        "correct": correct,
        "unparseable": unparseable,
        "per_class_accuracy": per_class,
        "ref_distribution": dict(ref_counts),
        "confusion": {rv: dict(confusion[rv]) for rv in VERDICTS},
    }


# Axes the QUALITY judge returns per answer (numeric 1-5) + the evidence arrays behind them.
QUALITY_AXES = ["groundedness", "completeness", "calibration", "reasoning_quality"]
QUALITY_EVIDENCE = ["invented_claims", "unaddressed_needs", "unsupported_inferences"]


def judge_answers(prompts, answers, ref_verdicts, *, judge_call, arm, parse_json,
                  max_tokens=1000, effort="low", concurrency=16, progress=True,
                  progress_every=None):
    """SHARED reasoning-quality eval pass — the ONE path both SeqKD and logit-KD use so the two
    techniques are scored on identical axes with identical code (no per-technique judge loop that
    could drift). Runs the canonical QUALITY_JUDGE_SYS over each produced answer.

    Args:
      prompts:       list[str]  the user prompt each answer responds to (for the judge context).
      answers:       list[str]  the model's produced answer text (student or teacher-ceiling arm).
      ref_verdicts:  list[str|None]  the reference verdict per row (from dataset), for `correct`.
      judge_call:    callable(system, user, *, max_tokens, effort) -> raw judge text. The caller
                     injects its bedrock-bound judge (routes via bedrock.judge_chat to the
                     configured JUDGE_MODEL_ID — GPT/Claude/Qwen), so this helper stays AWS-free.
      arm:           str label for the produced records.
      parse_json:    callable(text) -> dict|None  (the notebook's parse_json_block).
      concurrency:   number of in-flight judge calls (default 16). The judge is a Bedrock invoke —
                     network-bound — so threads parallelize it well; boto3/bedrock clients are
                     thread-safe for invoke (same as score_endpoint). concurrency=1 restores the
                     original sequential behaviour. Results are returned in eval order regardless
                     of completion order. Keep it within the bedrock client's max_pool_connections.
      progress:      if True (default), print a live feed as rows complete (count, rows/s, ETA,
                     running judge-failure tally) so a long judge pass is not silent. False silences.
      progress_every: update the progress line every N completed rows (default: about every 5%).

    Returns list of per-answer records with the SAME keys both harnesses/report code consume:
      arm, i, ref_verdict, pred_verdict, correct, groundedness, completeness, calibration,
      reasoning_quality, invented_claims/n_invented, unaddressed_needs/n_unaddressed,
      unsupported_inferences/n_unsupported, answer_chars, unparseable, judge_failed.
    A judge failure is flagged (judge_failed=True) not scored zero, so it can be EXCLUDED from
    quality means rather than defaming the arm the judge choked on.
    """
    def _judge_one(i):
        """Judge a single row; returns (i, record) and NEVER raises — a judge error is folded
        into judge_failed=True (so the row is excluded from quality means, not scored zero)."""
        prompt, ans, ref = prompts[i], answers[i] or "", ref_verdicts[i]
        if not ans:
            j, failed = {}, True
        else:
            # VERDICT-BLIND: the judge also decides ground-truth verdicts, so it grades the reasoning with the
            # verdict tag removed — otherwise agreement with its own verdict could leak into the reasoning score.
            user = f"PROMPT:\n{prompt}\n\nANSWER:\n{split_verdict(ans)[0]}\n\nScore it."
            try:
                j = parse_json(judge_call(QUALITY_JUDGE_SYS, user, max_tokens=max_tokens, effort=effort))
            except Exception:
                j = None  # judge invoke raised (throttle/timeout/etc) -> treat as a judge failure
            failed = not j
            j = j or {}
        # VERDICT is always the DETERMINISTIC tag parse (extract_verdict), identical for both
        # techniques — so verdict accuracy is not contaminated by the judge's own reading. The
        # judge supplies ONLY the reasoning-quality axes + evidence arrays.
        pred = extract_verdict(ans)
        rec = {
            "arm": arm, "i": i, "ref_verdict": ref, "pred_verdict": pred,
            "correct": bool(pred and ref and pred == ref),
            "groundedness": j.get("groundedness"), "completeness": j.get("completeness"),
            "calibration": j.get("calibration"), "reasoning_quality": j.get("reasoning_quality"),
            "invented_claims": j.get("invented_claims") or [],
            "n_invented": len(j.get("invented_claims") or []),
            "unaddressed_needs": j.get("unaddressed_needs") or [],
            "n_unaddressed": len(j.get("unaddressed_needs") or []),
            "unsupported_inferences": j.get("unsupported_inferences") or [],
            "n_unsupported": len(j.get("unsupported_inferences") or []),
            "answer_chars": len(ans), "unparseable": pred is None,
            "notes": j.get("notes", ""), "judge_failed": bool(failed),
        }
        # DETERMINISTIC no-reasoning floor: strip the <think> scratchpad + the verdict tag and see
        # what REASONING is actually left. A bare verdict (e.g. "<verdict>partial_fit</verdict>") or
        # a contentless one-liner shows no reasoning, so the reasoning axes must be 1 — never the
        # mid-range score a judge can hand out for "no errors" on an empty answer (that inflated the
        # labels-only baseline to ~teacher-level reasoning, which is nonsense). Backstops the judge's
        # NO-REASONING RULE. Verdict accuracy is unaffected (it uses the tag, not these axes).
        _reasoning_text, _ = split_verdict(ans)
        if not failed and len(_reasoning_text.strip()) < _MIN_REASONING_CHARS:
            for _ax in ("groundedness", "completeness", "calibration", "reasoning_quality"):
                rec[_ax] = 1
            rec["notes"] = "no reasoning: verdict-only answer (reasoning axes floored to 1)"
        return i, rec

    n = len(prompts)
    rows = [None] * n  # fill by index so output order == input order regardless of completion order

    import time as _time
    start = _time.time()
    done = fail_so_far = 0
    step = progress_every if progress_every and progress_every > 0 else max(1, n // 20)

    def _report():
        elapsed = _time.time() - start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (n - done) / rate if rate > 0 else 0.0
        tag = f" | {fail_so_far} judge-fail" if fail_so_far else ""
        print(f"  [judge {arm}] {done}/{n} | {rate:4.1f} rows/s | ETA {eta:5.0f}s{tag}", flush=True)

    if concurrency and concurrency > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = {ex.submit(_judge_one, i): i for i in range(n)}
            for fut in as_completed(futs):
                i, rec = fut.result()
                rows[i] = rec
                done += 1
                if rec["judge_failed"]:
                    fail_so_far += 1
                if progress and (done % step == 0 or done == n):
                    _report()
    else:
        for i in range(n):
            _, rec = _judge_one(i)
            rows[i] = rec
            done += 1
            if rec["judge_failed"]:
                fail_so_far += 1
            if progress and (done % step == 0 or done == n):
                _report()

    n_fail = sum(1 for r in rows if r["judge_failed"])
    if n_fail:
        print(f"judge_answers [{arm}]: {n} rows | {n - n_fail} scored | {n_fail} judge-failed "
              f"(excluded from quality means)")
    return rows


def quality_rollup(judge_rows):
    """Aggregate judge_answers records (one arm's worth) into mean-per-axis + evidence rates,
    EXCLUDING judge-failed rows from the means (a judge failure is not a quality signal). Returns
    {axis: mean, ..., 'verdict_accuracy', 'n', 'n_judge_failed', 'mean_invented'/'unaddressed'/
    'unsupported'}. Shared so SeqKD and logit-KD roll up quality identically."""
    valid = [r for r in judge_rows if not r.get("judge_failed")]
    n = len(valid)
    def mean(key):
        xs = [r[key] for r in valid if r.get(key) is not None]
        return round(sum(xs) / len(xs), 3) if xs else None
    out = {ax: mean(ax) for ax in QUALITY_AXES}
    out["verdict_accuracy"] = (round(sum(1 for r in judge_rows if r.get("correct")) / len(judge_rows), 3)
                               if judge_rows else None)
    out["n"] = len(judge_rows)
    out["n_judge_failed"] = sum(1 for r in judge_rows if r.get("judge_failed"))
    for ev in QUALITY_EVIDENCE:
        nkey = {"invented_claims": "n_invented", "unaddressed_needs": "n_unaddressed",
                "unsupported_inferences": "n_unsupported"}[ev]
        out["mean_" + nkey] = round(sum(r[nkey] for r in valid) / n, 3) if n else None
    # Per-row-derived summary so a REFERENCE arm loaded from this rollup (e.g. teacher-ceiling in a
    # downstream stage that doesn't re-score it) can still populate the report's failure-mode,
    # distribution, and capacity-wall panels — not just the mean-tenet/accuracy panels.
    #   *_rate: fraction of answers exhibiting the failure (0-1), matching the scored-arm panels.
    #   mean_chars: mean answer length (the capacity-wall x-axis).
    #   reasoning_quality_hist: count of answers at each 1-5 score (the distribution panel).
    out["hallucination_rate"] = round(sum(1 for r in valid if r.get("n_invented", 0) > 0) / n, 3) if n else None
    out["bluff_rate"] = round(sum(1 for r in valid if r.get("n_unsupported", 0) > 0) / n, 3) if n else None
    out["unparseable_rate"] = (round(sum(1 for r in judge_rows if r.get("unparseable")) / len(judge_rows), 3)
                               if judge_rows else None)
    out["mean_chars"] = (round(sum(r.get("answer_chars", 0) for r in valid) / n, 1) if n else None)
    _hist = {s: 0 for s in range(1, 6)}
    for r in valid:
        rq = r.get("reasoning_quality")
        if rq is not None and int(rq) in _hist:
            _hist[int(rq)] += 1
    out["reasoning_quality_hist"] = _hist
    return out


def persist_result(results_dir, arm, metrics, resource_facts=None, top_k=None, extra=None,
                   technique=None):
    """Write one arm's evaluation record to results_dir/<file>.json.

    arm: e.g. "live", "offline_k64", "seq-KD". technique: e.g. "logit-kd-live",
    "logit-kd-offline", "seqkd" — tags the record so the consolidated Compare can group arms
    across techniques. The filename is technique-qualified (``<technique>__<arm>.json``) when a
    technique is given, so same-named arms from different techniques never collide; falls back to
    ``<arm>.json`` for legacy callers. top_k: int or None. resource_facts: training-job facts.
    Compare consumes these files; each notebook writes its own arms' records into the SHARED dir.
    """
    os.makedirs(results_dir, exist_ok=True)
    record = {
        "arm": arm,
        "technique": technique,
        "top_k": top_k,
        "metrics": metrics,
        "resource_facts": resource_facts or {},
    }
    if extra:
        record.update(extra)
    fname = (f"{technique}__{arm}" if technique else arm)
    # filesystem-safe
    fname = re.sub(r"[^A-Za-z0-9_.-]", "_", fname)
    path = os.path.join(results_dir, f"{fname}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    return path


def load_results(results_dir):
    """Load all arm records from results_dir into a list of dicts (sorted by arm)."""
    records = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(p) as f:
            records.append(json.load(f))
    return records


def make_judge_call(bedrock, model_id=None, *, max_tokens=2000, effort="low"):
    """Build the `judge_call(system, user, max_tokens=..., effort=...)` closure that every stage's
    eval defines identically — binding the bedrock client + judge model id so it isn't copy-pasted
    per notebook. Routes through bedrock.judge_chat (family-dispatch GPT / Claude / Qwen).

    bedrock: an already-constructed bedrock-runtime client (caller owns pool sizing).
    model_id: the QUALITY judge model; defaults to this module's JUDGE_MODEL_ID.
    max_tokens / effort: per-call defaults (overridable at call time). SeqKD historically used
    max_tokens=2000, effort='medium'; pass those explicitly if desired.
    """
    from bedrock import judge_chat as _judge_chat   # sibling shared module (no AWS import here)
    mid = model_id or JUDGE_MODEL_ID

    def judge_call(system, user, max_tokens=max_tokens, effort=effort):
        max_tokens = max(max_tokens, 2000)   # GPT reasoning models spend tokens before the JSON; 1000 truncates
        return _judge_chat(bedrock, mid, system, user, max_tokens=max_tokens, effort=effort)

    return judge_call
