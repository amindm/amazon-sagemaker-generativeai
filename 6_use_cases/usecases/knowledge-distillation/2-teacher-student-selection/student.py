"""Stage-2b (student selection) helpers — moved out of teacher.py so the module boundary matches
the notebook split (2a-teacher = teacher A/B selection; 2b-student = student selection + the
shared base-endpoint deploy + baseline/teacher-ceiling benchmarks).

Holds: the candidate student list + default, the HF->JumpStart id map, the availability probe
used to scope the Step-5 student dropdown, and the per-TECHNIQUE compatibility gate
(`technique_support` / `require_technique`) that decides which techniques are valid for a given
teacher/student pair. teacher.py re-exports the older names for back-compat.
"""

# Qwen3-family tokenizer/vocab size (verified: AutoTokenizer.vocab_size == 151643). Kept for
# back-compat; compatibility is now decided by tokenizer FAMILY (see tokenizer_family), not by
# comparing against this one constant.
QWEN3_VOCAB_SIZE = 151643

# Candidate STUDENTS the user chooses among in stage 2b (written to student_config.json, read by
# stages 3-6 instead of a hardcoded id). Each must be meaningfully SMALLER than the teacher so the
# distillation puts a real capacity gap under test. Students may be from a different model family
# than the teacher: text-only techniques still apply; tokenizer-dependent ones are gated off (see
# technique_support). Default = 1.7B (stage-3 D-02).
CANDIDATE_STUDENTS = [
    "Qwen/Qwen3-1.7B",     # default (D-02): family match, identical tokenizer, ~13x active-param gap vs the 235B/32B teacher
    "Qwen/Qwen3-0.6B",     # smallest — cheapest to serve; hardest capacity test
    "Qwen/Qwen3-4B",       # more capacity; larger serving footprint
    "Qwen/Qwen3-8B",       # largest "small" option; narrows the teacher gap
    "openai/gpt-oss-20b",  # GPT-OSS family (21B MoE, ~3.6B active); pairs with the gpt-oss-120b teacher
]
DEFAULT_STUDENT = "Qwen/Qwen3-1.7B"

# Stages 3/4 (SFT-labels, SeqKD) train the student via a SageMaker JumpStart model (SFTTrainer),
# which is identified by a *JumpStart model id*, NOT the HF repo id. (Stages 5/6 load the student's
# weights by HF id directly, so they need no mapping.) Map the selectable students -> their
# JumpStart ids so a student picked in stage 2b actually drives BOTH training and serving. Only
# ids verified to exist in JumpStart belong here; `jumpstart_for` raises for anything unmapped so
# a stage refuses to silently fall back to a DIFFERENT base than the one selected.
HF_TO_JUMPSTART = {
    "Qwen/Qwen3-0.6B": "huggingface-reasoning-qwen3-06b",   # NB: JumpStart id is 'qwen3-06b' (no hyphen), unlike the others
    "Qwen/Qwen3-1.7B": "huggingface-reasoning-qwen3-1-7b",
    "Qwen/Qwen3-4B":   "huggingface-reasoning-qwen3-4b",
    "Qwen/Qwen3-8B":   "huggingface-reasoning-qwen3-8b",
    "openai/gpt-oss-20b": "openai-reasoning-gpt-oss-20b",    # hub recipes include finetuning_sft_lora (us-west-2, 2026-10-28)
    # All verified present in SageMakerPublicHub (describe_hub_content / list_hub_contents). The
    # JumpStart id naming is inconsistent across models, so ids are looked up, not pattern-derived.
    # Per-region availability is confirmed at runtime by student_availability (a hub model can be
    # region-gated).
}


def jumpstart_for(hf_id):
    """JumpStart model id for a selected student HF id (stage-3/4 SFT training/base). Raises loudly
    for an unmapped student so SFT/SeqKD never silently train a different base than the one selected."""
    try:
        return HF_TO_JUMPSTART[hf_id]
    except KeyError:
        raise KeyError(
            f"No JumpStart model id mapped for student {hf_id!r}. Stages 3/4 train via JumpStart "
            f"and cannot proceed without it. Add it to HF_TO_JUMPSTART in student.py "
            f"(known: {sorted(HF_TO_JUMPSTART)}), or run this student through stage 5 (logit KD), "
            f"which loads by HF id and needs no JumpStart mapping.")


# --------------------------------------------------------------------------------------------
# Per-technique compatibility gate
# --------------------------------------------------------------------------------------------
# Technique keys match the `technique` tags each stage persists to ../results (logit-kd covers
# both the live and offline arms of stage 5).
TECHNIQUES = ("sft-labels", "seqkd", "logit-kd", "onpolicy-kd")

# Techniques that distill the teacher's per-token DISTRIBUTION. Their loss compares teacher and
# student logits position-by-position over the same token ids, so they are only meaningful when
# teacher and student share one tokenizer/vocab. Cross-family pairs (Qwen <-> GPT-OSS) cannot run
# them. (Cross-vocabulary distillation — ULD loss / token alignment — is a research add-on, not
# implemented here.)
TOKENIZER_BOUND_TECHNIQUES = ("logit-kd", "onpolicy-kd")

# Model families the stage-5/6 CUSTOM training scripts (src/train.py, precompute_teacher_logits.py)
# currently support. They load bf16 weights and LoRA-target Qwen's per-projection MLP modules;
# GPT-OSS ships MXFP4 MoE weights with fused expert parameters, which those scripts don't handle
# yet. This is an IMPLEMENTATION gap (same-family GPT-OSS logit/on-policy KD is valid in principle),
# distinct from the cross-family VALIDITY gap above.
CUSTOM_SCRIPT_FAMILIES = ("qwen3", "gpt-oss")   # gpt-oss: src/kd_models.py (MXFP4 dequant + expert LoRA), 2026-11-03


def tokenizer_family(model_id):
    """Tokenizer family for a model id in EITHER namespace (HF repo id or Bedrock model id).

    Models in the same family share one tokenizer/vocab: 'qwen3' (151643, every Qwen3 size incl.
    the 235B-A22B-2507 teacher) and 'gpt-oss' (o200k_harmony, both 20b and 120b). Returns None for
    an unknown model — callers treat that as NOT tokenizer-compatible (fail closed)."""
    m = (model_id or "").lower()
    if "gpt-oss" in m:
        return "gpt-oss"
    if "qwen3" in m:
        return "qwen3"
    return None


def technique_support(teacher_id, student_id):
    """Which techniques can run for this teacher/student pair, and why not when they can't.

    teacher_id / student_id may be HF repo ids or Bedrock ids. Returns
    {technique: {"ok": bool, "reason": str}} for every key in TECHNIQUES:
      * sft-labels / seqkd — text-only (train on the teacher's VERDICT / REASONING TEXT), so valid
        across families; need only a JumpStart mapping for the student (stages 3/4 train via
        JumpStart).
      * logit-kd / onpolicy-kd — need the SAME tokenizer family (validity), AND both models in a
        family the custom stage-5/6 scripts support (implementation).
    """
    tf, sf = tokenizer_family(teacher_id), tokenizer_family(student_id)
    out = {}
    js = student_id in HF_TO_JUMPSTART
    for tech in ("sft-labels", "seqkd"):
        out[tech] = ({"ok": True, "reason": "text-only technique — valid across model families"}
                     if js else
                     {"ok": False, "reason": f"no JumpStart mapping for student {student_id!r} "
                                             "(add it to HF_TO_JUMPSTART)"})
    for tech in TOKENIZER_BOUND_TECHNIQUES:
        if tf is None or sf is None or tf != sf:
            out[tech] = {"ok": False, "reason": (
                f"cross-family pair (teacher tokenizer={tf or 'unknown'}, student={sf or 'unknown'}): "
                "logit/on-policy KD compare per-token distributions and need ONE shared vocabulary")}
        elif tf not in CUSTOM_SCRIPT_FAMILIES:
            out[tech] = {"ok": False, "reason": (
                f"valid for this same-family ({tf}) pair, but NOT YET SUPPORTED: the stage-5/6 "
                f"training scripts support {list(CUSTOM_SCRIPT_FAMILIES)} only (GPT-OSS needs MXFP4 "
                "dequantization + expert-aware LoRA targets)")}
        else:
            out[tech] = {"ok": True, "reason": f"shared {tf} tokenizer"}
    return out


def allowed_techniques(teacher_id, student_id):
    """The technique keys that can run for this pair (convenience over technique_support)."""
    return [t for t, v in technique_support(teacher_id, student_id).items() if v["ok"]]


def require_technique(technique, teacher_id, student_id, *, hint=None):
    """Fail fast at the top of a stage notebook if `technique` can't run for this pair.

    Raises RuntimeError with the reason, so "Run All" stops before uploading data or launching a
    job (a cross-family logit-KD run would train without error and produce meaningless numbers).
    Compare (stage 7) simply has no arm for a skipped technique. `hint` is an optional
    stage-specific fix appended to the message (e.g. which config knob picks the teacher)."""
    s = technique_support(teacher_id, student_id).get(technique)
    if s is None:
        raise KeyError(f"unknown technique {technique!r}; expected one of {TECHNIQUES}")
    if not s["ok"]:
        raise RuntimeError(
            f"Technique '{technique}' is not available for teacher={teacher_id!r} -> "
            f"student={student_id!r}: {s['reason']}. Skip this stage for this pair; the other "
            f"techniques ({', '.join(allowed_techniques(teacher_id, student_id)) or 'none'}) still run, "
            "and the stage-7 Compare shows only the arms that ran."
            + (f" HINT: {hint}" if hint else ""))
    print(f"[technique gate] {technique}: OK ({s['reason']})")
    return True


def student_availability(region, candidates=None):
    """Per-student availability for the CURRENT region, used to scope the stage-2b dropdown.

    Availability is pathway-aware:
      * logit KD (stage 5) loads by HF id in the training container -> region-INDEPENDENT. (Whether
        logit KD is VALID/SUPPORTED for the pair is a separate question — see technique_support.)
      * SFT/SeqKD (stages 3/4) train via JumpStart -> region-DEPENDENT. A student is runnable there
        only if it has a HF_TO_JUMPSTART id AND that JumpStart model resolves in `region`.

    Returns {hf_id: {'seqkd': bool|None, 'logit': True, 'jumpstart_id': str|None, 'note': str}}.
    `seqkd` is None when availability could NOT be determined (SDK/API unavailable) — callers must
    treat None as "unknown, don't exclude" (fail-safe: never hide the default on a failed probe).
    """
    candidates = candidates or CANDIDATE_STUDENTS
    out = {}
    _sm = None
    try:
        import boto3
        _sm = boto3.client("sagemaker", region_name=region)
    except Exception:
        _sm = None

    def _js_in_region(js_id):
        if js_id is None:
            return False
        if _sm is None:
            return None
        try:
            r = _sm.describe_hub_content(HubName="SageMakerPublicHub",
                                         HubContentType="Model", HubContentName=js_id)
            return r.get("HubContentStatus", "").lower() in ("available", "")
        except _sm.exceptions.ResourceNotFound:
            return False
        except Exception:
            return None
    for hf in candidates:
        js = HF_TO_JUMPSTART.get(hf)
        seq = _js_in_region(js) if js else False
        if js is None:
            note = "JumpStart: no mapping (SFT/SeqKD unavailable)"
        elif seq is True:
            note = "JumpStart: available in region"
        elif seq is None:
            note = "JumpStart: availability unknown (probe unavailable)"
        else:
            note = "JumpStart: not in region (SFT/SeqKD unavailable)"
        out[hf] = {"seqkd": seq, "logit": True, "jumpstart_id": js, "note": note}
    return out
