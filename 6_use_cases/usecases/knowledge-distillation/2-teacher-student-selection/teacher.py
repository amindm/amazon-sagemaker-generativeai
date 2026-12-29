"""Stage-2 (teacher selection) method.

Candidate teachers generate fit-reasoning on the stage-1 prompts; a strict
LLM-judge scores that reasoning on five axes; the winner is chosen and recorded.
The winner's reasoning then becomes the shared `teacher_reasoning` (and its
verdict the `reference_verdict`) in the dataset stages 3/4 consume.

Stage-local because these system prompts and the selection procedure are the
method of THIS stage; generic parsing lives in shared/seqkd_utils.

Model choice recorded here reflects the 2026-09-19 teacher-prompt sweep + fixed-prompt A/B
(see 2-teacher/SPEC.md S2-08): after standardizing BOTH candidates on the selected s1
"dealbreaker" scoring prompt (the fair apples-to-apples control — s1 is tuned to neither
model, unlike s7 which was engineered for 32B), Qwen3-235B-A22B was the stronger teacher on
the independent verdict judge (overall accuracy 69% vs 32B 63%, commit precision 69% vs 63%,
good-precision 78% vs 62%; N=250). 235B led at EVERY fixed prompt (baseline / s1 / s7), so the
ranking is robust to the prompt control. 32B is cheaper/faster (smaller approach-A co-resident
teacher) but did not come close enough on target quality to justify the smaller model. Both
share the Qwen3 tokenizer (vocab 151643) so either is valid for logit KD; 235B's cost is
approach-A hardware size, not validity. One teacher is used by BOTH techniques so their
comparison reflects the method, not teacher capacity. Stage 2 re-runs that comparison;
teacher_config.json records the winner.
"""

# Candidate teachers OFFERED in the stage-2a audition. The notebook's Step 1b multi-select picks
# which of these are actually auditioned (every auditioned teacher generates on every prompt and
# is judged, so each one adds ~len(prompts) generations + judge calls).
# Teachers may come from different model FAMILIES than the student. Tokenizer sharing is no longer
# a gate on the teacher choice — it is a per-TECHNIQUE gate (student.technique_support): text-only
# techniques (SFT-labels, SeqKD) work across families; logit KD / on-policy need a shared tokenizer.
CANDIDATE_TEACHERS = [
    "qwen.qwen3-235b-a22b-2507-v1:0",
    "qwen.qwen3-32b-v1:0",
    "openai.gpt-oss-120b-1:0",          # GPT-OSS family (o200k_harmony tokenizer); <reasoning> stripped
]

# Pre-ticked in the Step 1b multi-select, and what a headless "Run All" (no clicks) auditions.
# Kept at the original Qwen pair so adding a candidate above never silently raises the 2a cost;
# tick GPT-OSS-120B (or edit this list) to audition it.
DEFAULT_AUDITION_TEACHERS = [
    "qwen.qwen3-235b-a22b-2507-v1:0",
    "qwen.qwen3-32b-v1:0",
]
assert set(DEFAULT_AUDITION_TEACHERS) <= set(CANDIDATE_TEACHERS), \
    "DEFAULT_AUDITION_TEACHERS must be a subset of CANDIDATE_TEACHERS"

# Student-selection helpers moved to student.py (stage-2b); the module boundary matches the
# notebook split (2a-teacher / 2b-student). Re-exported here for back-compat with callers
# that still do `from teacher import ...`. QWEN3_VOCAB_SIZE is a shared pin used by both.
from student import (QWEN3_VOCAB_SIZE, CANDIDATE_STUDENTS, DEFAULT_STUDENT,  # noqa: F401
                     HF_TO_JUMPSTART, jumpstart_for, student_availability)   # noqa: F401

# Bedrock and HuggingFace name the SAME model differently. Stage 2 selects a teacher
# using Bedrock (for generation + judging), so the winner is recorded as a *Bedrock*
# model id. But stage 4 (logit KD) loads the teacher's WEIGHTS locally on the GPU via
# HuggingFace `from_pretrained`, which needs the *HuggingFace repo id*. These are two
# different namespaces for the same model, so we map between them explicitly rather
# than assume one id works everywhere (passing a Bedrock id to from_pretrained raises
# HFValidationError). Stage 2 writes BOTH ids into teacher_config.json.
BEDROCK_TO_HF = {
    "qwen.qwen3-32b-v1:0": "Qwen/Qwen3-32B",
    "qwen.qwen3-235b-a22b-2507-v1:0": "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "openai.gpt-oss-120b-1:0": "openai/gpt-oss-120b",
}


def hf_repo_for(bedrock_id):
    """Return the HuggingFace repo id for a Bedrock teacher id (for loading weights in
    stage 4). Raises if unmapped, so an unknown teacher fails loudly here rather than
    with an opaque HFValidationError deep inside a training job."""
    try:
        return BEDROCK_TO_HF[bedrock_id]
    except KeyError:
        raise KeyError(
            f"No HuggingFace repo mapping for Bedrock teacher id {bedrock_id!r}. "
            f"Add it to BEDROCK_TO_HF in teacher.py (known: {sorted(BEDROCK_TO_HF)})."
        )
# Judge model ids + the shared VERDICT judge prompt now live canonically in shared/kd_eval.py
# (the judge is tied to the judge layer, not to this stage), so a judge swap / rubric edit
# happens in ONE place and no stage drifts. Re-exported here for back-compat with stage-2 imports.
# JUDGE_MODEL_ID = reasoning-QUALITY judge (Sonnet); VERDICT_JUDGE_MODEL_ID = verdict-CORRECTNESS
# arbiter (GPT-6-sol, S2-10 — most central on the 250-prompt cross-judge comparison, 95.2% vs
# consensus). Routed via bedrock.judge_chat so the family swap needs no caller change.
from kd_eval import (JUDGE_MODEL_ID, VERDICT_JUDGE_MODEL_ID,  # noqa: E402,F401
                     VERDICT_JUDGE_SYS)                       # noqa: E402,F401

# Reasoning-generation prompt. Its anti-bluffing rules (no comparative/normative
# gloss, declare unstated attributes, severity-weighted verdict) are exactly the
# behaviors the student must inherit — so they are also what the judge scores.
TEACHER_SYS = (
    "You are a meticulous shopping advisor. Given a product's attributes and a shopper's need, "
    "reason step by step, weighing each part of the need against a specific attribute. "
    "Cite the attribute by name and value when you use it. "
    "If the record does not state something the need asks about, say so explicitly as its own "
    "reasoning step -- for example 'the record does not state a noise level'. "
    "Never substitute what products of this type or brand typically do for a spec the record "
    "omits, and never estimate a figure the record does not give. This includes COMPARATIVE and "
    "NORMATIVE claims, which are the most common leak: do not say a stated value is 'quiet', "
    "'loud', 'library-quiet', 'powerful', 'efficient', 'spacious', 'budget-friendly', or "
    "'typical/standard for this class', and do not assert what a capacity, dimension, wattage or "
    "rating 'generally' or 'usually' means -- unless the record itself states that judgement. "
    "State the stated value and stop (e.g. 'the record states 44 dBA'), not '44 dBA, which is "
    "quiet'. A rating or star count is NOT evidence of durability, reliability or quality. Weigh "
    "only what the record states. "
    "BEFORE you reason, list every attribute the need depends on that the record does NOT state, "
    "in the unstated_attributes array. Each item you list is a gap you must NOT then fill with a "
    "typical value, a category norm, or a brand expectation anywhere in the reasoning. "
    "BE CONCISE: reason ONLY over the attributes that bear on the shopper's stated need. Do NOT "
    "enumerate every product spec or walk the whole record item by item — weigh the decision-"
    "relevant attributes and skip the rest, so you always reach the verdict within your budget. "
    "APPLICABILITY FIRST: before scoring, decide for each component of the need whether it even "
    "APPLIES to this product's category. A constraint that cannot apply to this kind of product "
    "(for example an electrical-draw, wattage, noise, or energy-efficiency requirement placed on a "
    "passive, non-powered item such as a door knob, water filter, shelf, bin, or bulb) is NOT a "
    "gap and NOT a match: EXCLUDE it from the fit decision entirely and do not hedge on it. Only a "
    "constraint that genuinely APPLIES to this category, and is left unstated or unconfirmable in "
    "the record, counts as a real gap. Do not confuse 'inapplicable' with 'unstated'. "
    "Then decide the verdict with this DECISION-CRITICAL gate (variant gate_dcm_appl — the "
    "gate + applicability rubric selected in the stage-2 teacher-prompt sweep; see S2-08). Apply "
    "the branches IN ORDER and name which one fires: "
    "(1) if a STATED attribute contradicts a MUST-HAVE -> poor_fit; "
    "(2) else if a DECISION-CRITICAL must-have (one the shopper's choice genuinely turns on) is "
    "NOT stated in the record, or two must-haves conflict -> partial_fit; "
    "(3) else (every applicable decision-critical must-have is satisfied by a stated attribute; "
    "only nice-to-haves may be missing) -> good_fit. "
    "Name which attributes you judged decision-critical and which branch fired. "
    "Do ALL of your reasoning first, then end your response with the verdict on its OWN FINAL LINE, "
    "wrapped in a tag exactly like <verdict>good_fit</verdict> (or partial_fit / poor_fit). The tag "
    "must be the LAST thing you output, it must contain exactly one of the three lowercase tokens "
    "with the underscore, and nothing may follow the closing </verdict>. Emit the tag once."
)

# Per-teacher rubric (S2-10). The gate_dcm_appl rubric above (TEACHER_SYS) is calibrated for the
# 235B teacher, which applies the "hedge on any unstated decision-critical must-have" branch with
# discrimination. The 32B teacher follows that branch too literally and COLLAPSES onto partial_fit
# (~65-69% partial, good_fit recall ~0.22 on held-out) — so it needs its OWN gate that commits by
# default and hedges only on a genuine multi-gap toss-up. The 2026-09-23 32B-specific sweep
# (two_gap vs conf_gate/majority) picked two_gap: on held-out N=100 vs both small judges it lifted
# 32B from avg-acc 0.54 (gate_dcm_appl) to 0.64 with no class collapsed (dist ~30/50/20). Sharing
# the grounding + applicability preamble with TEACHER_SYS keeps the two rubrics comparable; only
# the verdict gate differs. teacher_sys_for() routes each teacher to its own rubric.
TEACHER_SYS_32B = (
    "You are a meticulous shopping advisor. Given a product's attributes and a shopper's need, "
    "reason step by step, weighing each part of the need against a specific attribute. Cite the "
    "attribute by name and value when you use it. If the record does not state something the need "
    "asks about, say so explicitly. Never substitute what products of this type typically do for a "
    "spec the record omits, and never estimate a figure the record does not give; do not gloss a "
    "stated value as 'quiet', 'powerful', 'efficient', etc. unless the record says so. A rating is "
    "NOT evidence of durability or quality. BEFORE reasoning, list every attribute the need depends "
    "on that the record does NOT state. "
    "BE CONCISE: reason ONLY over the attributes that bear on the shopper's stated need; do NOT "
    "enumerate every product spec item by item, so you always reach the verdict within your budget. "
    "APPLICABILITY FIRST: a constraint that cannot apply to this product's category (for example "
    "an electrical-draw, wattage, noise, or energy-efficiency requirement placed on a passive, "
    "non-powered item such as a door knob, water filter, shelf, bin, or bulb) is NOT a gap and NOT "
    "a match -- EXCLUDE it from the fit decision entirely and do not hedge on it. Only a constraint "
    "that genuinely APPLIES to this category and is left unstated or unconfirmable is a real gap. "
    "Do not confuse 'inapplicable' with 'unstated'. "
    "Then decide the verdict with this TWO-GAP confidence gate (variant two_gap -- the 32B-specific "
    "rubric selected in the stage-2 teacher-prompt sweep; see S2-10). Commit by default; hedge only "
    "when uncertainty is real. Apply the branches IN ORDER and name which fires: "
    "(1) if a STATED attribute contradicts a MUST-HAVE -> poor_fit; "
    "(2) else if TWO OR MORE decision-critical must-haves are unstated/unconfirmable, or two "
    "must-haves conflict -> partial_fit; "
    "(3) else (the decision-critical must-haves are satisfied, or at most one minor one is "
    "unstated) -> good_fit. One incidental gap is NOT enough to hedge. "
    "Name which attributes you judged decision-critical and which branch fired. "
    "Do ALL of your reasoning first, then end your response with the verdict on its OWN FINAL LINE, "
    "wrapped in a tag exactly like <verdict>good_fit</verdict> (or partial_fit / poor_fit). The tag "
    "must be the LAST thing you output, it must contain exactly one of the three lowercase tokens "
    "with the underscore, and nothing may follow the closing </verdict>. Emit the tag once."
)

# Map each teacher to its own optimized rubric. TEACHER_SYS (gate_dcm_appl) is the default and
# 235B's rubric; the 32B teacher uses TEACHER_SYS_32B (two_gap). See S2-10. GPT-OSS-120B uses the
# default: a 3-prompt smoke test produced visible step-by-step reasoning ending in one <verdict>
# tag (3/3 matching the judge). That is NOT a calibration sweep — if its 2a verdict distribution
# collapses (as 32B's did), give it its own rubric here.
TEACHER_SYS_BY_TEACHER = {
    "qwen.qwen3-32b-v1:0": TEACHER_SYS_32B,
    "qwen.qwen3-235b-a22b-2507-v1:0": TEACHER_SYS,
}


def teacher_sys_for(teacher_id):
    """Return the teacher-system prompt optimized for `teacher_id`.

    Per-teacher rubrics (S2-10): the 32B teacher gets the two_gap confidence gate that pulls it
    out of the partial_fit collapse; every other teacher (default incl. 235B) gets the
    gate_dcm_appl rubric in TEACHER_SYS. Unknown ids fall back to TEACHER_SYS.
    """
    return TEACHER_SYS_BY_TEACHER.get(teacher_id, TEACHER_SYS)


JUDGE_SYS = (
    "You are a strict data-quality judge for product-fit reasoning traces that will be used as "
    "fine-tuning targets. Score five axes from 1 to 5.\n"
    "grounding: every factual claim traces to an attribute explicitly present in the record. "
    "Score 1 if any specific figure is asserted that the record does not state, OR if a stated "
    "value is given a comparative/normative gloss the record does not make.\n"
    "calibration: when the record is SILENT on a component of the need, the trace says so "
    "explicitly instead of filling the gap. Score 5 only if every genuine gap is both listed and "
    "left unfilled.\n"
    "coverage: each distinct component of the stated need is weighed against a specific named "
    "attribute. Score 1 if a component is ignored entirely.\n"
    "consistency: the verdict is the correct output of the trace's OWN component reasoning — i.e. "
    "the committed verdict follows from the gaps/conflicts the trace itself identified (a stated "
    "attribute contradicting a must-have -> poor_fit; a decision-critical must-have left "
    "unstated/unconfirmable -> partial_fit; all applicable must-haves satisfied -> good_fit). "
    "Score 1 for a reflexive hedge (partial_fit when the trace found no real gap or conflict) or a "
    "reckless commit (a verdict the trace's own analysis does not support).\n"
    "usefulness: the trace would actually help a shopper decide.\n"
    'Return ONLY JSON: {"grounding":n,"calibration":n,"coverage":n,"consistency":n,'
    '"usefulness":n}'
)

JUDGE_AXES = ["grounding", "calibration", "coverage", "consistency", "usefulness"]


# VERDICT_JUDGE_SYS (the independent verdict-correctness arbiter, S2-08/S2-09/S2-10) is now the
# canonical shared prompt in shared/kd_eval.py and is re-exported at the top of this module.
# JUDGE_SYS above stays here: it is the stage-2-SELECTION five-axis scorecard (its own scalar
# schema consumed by assess_scores/JUDGE_AXES/plot_teacher_ab), distinct from kd_eval's
# QUALITY_JUDGE_SYS (the evidence-array eval judge used by the stage-3/4 eval harnesses).


# Verdict parsing is generic and lives in shared/kd_eval; re-export it here so stage-2
# and stage-3 code that imports it `from teacher` gets the single shared implementation.
from kd_eval import extract_verdict  # noqa: E402,F401


def teacher_prompt(prompt_messages):
    """The user turn a candidate teacher answers = the stage-1 prompt itself."""
    return prompt_messages[0]["content"]


def assess_scores(candidate_records, judge_axes=JUDGE_AXES):
    """Aggregate judge scores per candidate teacher into mean-per-axis + overall.

    candidate_records: {teacher_id: [ {axis: score, ...}, ... ]} (one dict of
    judge scores per graded trace). Returns {teacher_id: {axis: mean, ...,
    'overall': mean, 'n': count, 'verdict_dist': {...}}}. The winner is the
    teacher with the best overall that also does NOT collapse onto one verdict.
    """
    out = {}
    for tid, rows in candidate_records.items():
        if not rows:
            out[tid] = {"overall": None, "n": 0}
            continue
        means = {ax: sum(r.get(ax, 0) for r in rows) / len(rows) for ax in judge_axes}
        means["overall"] = sum(means.values()) / len(judge_axes)
        means["n"] = len(rows)
        out[tid] = means
    return out


def score_correctness(teacher_verdicts, judge_verdicts):
    """Aggregate independent-verdict CORRECTNESS per teacher (S2-09).

    teacher_verdicts: {teacher_id: [verdict|None, ...]} aligned to the prompt order.
    judge_verdicts:   [verdict|None, ...] — the VERDICT_JUDGE_SYS reference, same order.

    Returns {teacher_id: {'accuracy', 'commit_precision', 'decisiveness', 'good_precision',
    'poor_precision', 'n'}}:
      accuracy         = matches judge over all paired prompts (partial included)
      decisiveness     = share of the teacher's answers that are good/poor (not partial)
      commit_precision = of those decisive commits, share that match the judge
    A good teacher is decisive AND its commits are correct — the operative definition from the
    2026-09-19 sweep. commit_precision guards against the s1 failure mode (decisive but reckless).
    """
    out = {}
    for tid, preds in teacher_verdicts.items():
        paired = [(p, j) for p, j in zip(preds, judge_verdicts) if p and j]
        n = len(paired)
        if not n:
            out[tid] = {"accuracy": None, "n": 0}
            continue
        acc = sum(1 for p, j in paired if p == j)
        dec = [(p, j) for p, j in paired if p in ("good_fit", "poor_fit")]
        good = [(p, j) for p, j in paired if p == "good_fit"]
        poor = [(p, j) for p, j in paired if p == "poor_fit"]
        out[tid] = {
            "accuracy": acc / n,
            "decisiveness": len(dec) / n,
            "commit_precision": (sum(1 for p, j in dec if p == j) / len(dec)) if dec else None,
            "good_precision": (sum(1 for p, j in good if j == "good_fit") / len(good)) if good else None,
            "poor_precision": (sum(1 for p, j in poor if j == "poor_fit") / len(poor)) if poor else None,
            "n": n,
        }
    return out


def choose_winner(assessment, verdict_dists=None, correctness=None, max_class_share=0.85):
    """Choose the teacher. Selection reflects the operative definition of a good teacher
    (S2-08/S2-09): verdict CORRECTNESS is primary, reasoning QUALITY is the tiebreaker.

    - `assessment`  : five-axis reasoning-quality means per teacher (from `assess_scores`).
    - `correctness` : per-teacher independent-verdict correctness (from `score_correctness`).
                      When provided, the winner is the eligible teacher with the best
                      verdict `accuracy`; the five-axis `overall` breaks near-ties (<0.02).
                      When None, falls back to the legacy reasoning-quality-only selection
                      (best `overall`) — so old callers still work.
    - Collapse gate : any teacher skewed >max_class_share onto one verdict class is
                      disqualified (teaches the class prior, not the reasoning).
    Returns (winner_id, rationale).
    """
    eligible = []
    for tid, m in assessment.items():
        if not m.get("overall"):
            continue
        collapsed = False
        if verdict_dists and tid in verdict_dists:
            dist = verdict_dists[tid]
            tot = sum(dist.values()) or 1
            if max(dist.values()) / tot > max_class_share:
                collapsed = True
        eligible.append((tid, m["overall"], collapsed))
    non_collapsed = [e for e in eligible if not e[2]]
    pool = non_collapsed or eligible

    if correctness:
        # Primary = verdict accuracy; secondary (near-tie breaker) = five-axis overall.
        def acc(tid):
            c = correctness.get(tid) or {}
            return c.get("accuracy") if c.get("accuracy") is not None else -1.0
        ranked = sorted(pool, key=lambda e: (acc(e[0]), e[1]), reverse=True)
        winner = ranked[0]
        wc = correctness.get(winner[0]) or {}
        best_acc = acc(winner[0])
        near = [e for e in ranked if best_acc - acc(e[0]) < 0.02]
        if len(near) > 1:  # accuracy tie -> reasoning-quality decides
            winner = max(near, key=lambda e: e[1])
            wc = correctness.get(winner[0]) or {}
            tie = f"; verdict-accuracy near-tie broken by reasoning quality (overall {winner[1]:.2f})"
        else:
            tie = ""
        cp = wc.get("commit_precision")
        rationale = (
            f"best independent-verdict accuracy ({best_acc:.0%}"
            + (f", commit precision {cp:.0%}" if cp is not None else "") + ")"
            + tie
            + ("" if winner in non_collapsed else "; note: all candidates showed verdict collapse")
        )
        return winner[0], rationale

    # Legacy path: reasoning-quality-only (no correctness supplied).
    winner = max(pool, key=lambda e: e[1])
    rationale = (f"best overall judge score ({winner[1]:.2f})"
                 + ("" if winner in non_collapsed else "; note: all candidates showed verdict collapse"))
    return winner[0], rationale
