# Stage 5 — Logit-based KD: engineering spec

Scope of this document: the requirements, decisions and open risks behind the logit-KD
notebooks (`01 - Logit-KD Starter.ipynb` overview, `03 - Logit-KD Live.ipynb`,
`02 - Logit-KD Precompute.ipynb`)   # (the consolidated cross-technique Compare is now its own stage 7) and the custom training scripts
in `src/`. The pipeline-level contract lives in the **root `SPEC.md`**; the SeqKD method it
is compared against is in `../4-sequence-kd/SPEC.md`.

> **Pipeline context.** This is **stage 5**. It consumes stage 2's `dataset.jsonl` (projecting
> `prompt_messages`; it **ignores** `teacher_reasoning` — it distills from the teacher's
> logits, not its text) and `teacher_config.json` (the chosen teacher). Distinct from
> SeqKD (stage 4) only in the loss: KL against the teacher's next-token distribution.

Last updated 2026-09-16.

## 1. Objective

Distill the stage-2 teacher into the student by matching the teacher's **next-token
probability distribution** (soft targets, KL divergence) over the completion span, and
demonstrate the same objective in two operational shapes so the cost/quality tradeoff is
measured, not asserted:

* **Live — co-resident (live teacher):** the teacher runs inside the training job and
  produces full-vocabulary soft targets every step. Exact; needs a big multi-GPU box.
* **Offline — precomputed top-k:** the teacher runs once offline; students train on the
  stored top-k logits on small boxes, enabling a **top-k comparison** (k=8 vs k=128) from one
  teacher run.

## 2. Deliverables

| Deliverable | State | Location |
|---|---|---|
| Overview / index notebook | complete | `01 - Logit-KD Starter.ipynb` |
| Live workflow notebook | complete; end-to-end run pending clean hardware run | `03 - Logit-KD Live.ipynb` |
| Offline workflow notebook (precompute + sweep) | complete; offline sweep runs Completed | `02 - Logit-KD Precompute.ipynb` |
| Training + precompute scripts | complete; CPU-unit-tested | `src/train.py`, `src/precompute_teacher_logits.py` |
| Per-arm eval diagnostic (`plot_arm_eval`) | complete (added 2026-09-15) | `../shared/seqkd_utils/report.py` |
| Robust verdict parsing + chat-template eval prompting + verdict format hint | complete (2026-09-16; unparseable ~93%→~1–3%, no retrain) | `../shared/kd_eval.py`, `../shared/kd_serve.py`, A & B notebooks |
| This spec | complete | `SPEC.md` |
| README | complete | `README.md` |

## 3. KPIs

| KPI | Definition | Target |
|---|---|---|
| Endpoint health (per arm) | share of eval generations that succeeded (not errored) | ~100%; a broken endpoint must be caught here, not read as low accuracy |
| Format compliance (per arm) | share of successful generations that parse to a verdict | above ~95%; low values mean truncation or label drift, not model quality (see §4.8) |
| Verdict accuracy | match against `reference_verdict` on the held-out slice | quoted against the majority baseline; per-arm |
| Top-k curve | accuracy vs k (B), against A as the full-distribution baseline | show how little of the distribution is needed |
| Resource vs quality | billable seconds per arm vs accuracy | quantify the cost of A's exactness vs B's cheap trains |
| Error type | confusion per arm (decisive vs hedged-to-partial) | low-k B should not collapse good/poor into partial |

## 4. Requirements

### 4.1 Data projection
* Reads the **canonical split** from stage 2 (`../2-teacher-student-selection/data/dataset.{train,val,test}.jsonl`,
  75 / 10 / 15 stratified by verdict, seed=13) and PROJECTS each file into `{messages:[user, assistant=teacher_reasoning],
  reference_verdict}` -> `data/{train,val,test}.jsonl`. This stage does NOT re-split (see root P-12).
  Logit KD distills from logits, but the files still carry the completion span the KL loss operates
  over, so the format matches SeqKD's — the difference is the loss, not the data.
* **val** is fed to training as the `val` channel; train.py computes a held-out `val_loss`
  (hard-label CE on the completion span, approach-independent so A and B are comparable) per epoch
  and logs it to MLflow — the overfitting/repetition signal. **test** is the disjoint slice the
  endpoint eval scores accuracy on.

### 4.2 Teacher id (S4-01)
* The teacher's weights are loaded via HuggingFace `from_pretrained`, so both notebooks set
  `TEACHER_MODEL_ID = _tcfg.get("teacher_hf_id") or _tcfg["teacher_id"]` — the HF repo id
  written by stage 2 (`Qwen/Qwen3-32B`), falling back to the Bedrock id only for older
  configs. Passing a Bedrock id to `from_pretrained` raises HFValidationError (see stage-2
  S2-05).

### 4.3 Custom training path (`src/train.py`)
* Runs as the entry script of a `sagemaker.train.ModelTrainer` job (custom container, NOT
  managed SFTTrainer — logit KD needs a custom KL loss and, for A, the teacher in the loop).
* `--logit-source {live,precomputed}` is the live/offline switch; both share the student, tokenizer,
  data pipeline, KD loss and checkpointing.
* KD loss: `alpha * KL(teacher || student, T) * T^2 + (1-alpha) * CE(hard labels)`, computed
  on shifted completion positions only. Defaults `alpha=0.8`, `T=2.0`. Teacher logits are
  detached soft targets. Student uses LoRA by default. bf16 wide tensors; the small selected
  slice upcasts to fp32 for the softmax/KL reduction.

### 4.4 Precompute + sweep (`src/precompute_teacher_logits.py`, approach B)
* Teacher runs once, storing per-token top-k logits: `topk_indices.pt`, `topk_values.pt`,
  `meta.json`. Output written **loose** (`compression_type="NONE"`) so the sweep's
  `teacher_logits` channel reads them directly.
* Tokenization MUST match train.py (same tokenizer = the *student* tokenizer, chat template,
  max_seq_len). Teacher and student share the Qwen3 vocab (151643) — the validity precondition.
* The comparison trains at k ∈ {8, 128} by truncating the stored (descending-sorted) top-k; a
  wider sweep (1,8,32,128) found accuracy + reasoning are INSENSITIVE to k on this task (all
  within CI), so it was trimmed to two sanity-check arms;
  one teacher run feeds the whole curve.

### 4.5 Job launch resilience (S4-02, S4-03)
* Training jobs are launched with `wait=False` (except precompute, which the sweep depends
  on). A **status poller** cell follows each launch: it resolves each base name to its latest
  actual job via `K._jobs_by_prefix`, refreshes status in place until all reach a terminal
  state, and surfaces the FailureReason on failure. Interrupting the poller only stops
  watching; the remote jobs keep running.
* Every job passes `environment=CONTAINER_ENV` = `{HF_HUB_ENABLE_HF_TRANSFER, PIP_RETRIES=5,
  PIP_DEFAULT_TIMEOUT=60}` — a dropped connection while installing `requirements.txt` once
  failed a job mid-download (`IncompleteRead`); the pip-retry env makes the container's
  install retry instead of failing the whole (expensive) job.
* **Capacity resilience (S4-10):** every training job requests an ordered **instance
  preference list** (≤5 types) via `make_trainer(instance_preferences=...)` instead of a
  single instance type, so SageMaker launches on the first type with capacity rather than
  failing/looping on InsufficientInstanceCapacity. Feature-detected with a fallback to the
  first preference on an SDK that predates it (`kd_common.SUPPORTS_INSTANCE_PREFERENCES`).

### 4.6 Per-arm evaluation diagnostic (S4-04) — the headline requirement
* Each arm is deployed (LoRA student as an adapter IC on the shared DJL-LMI base endpoint),
  scored on the held-out eval, results persisted
  to `results/<arm>.json`, endpoint torn down. Then **before the cross-arm comparison**, a
  per-arm health check (`plot_arm_eval`) renders:
  * a health banner that **leads with generation errors** — a broken endpoint (most calls
    errored) is called out in red as *not a model-quality result*, so it is never mistaken
    for a low-accuracy model (the failure mode that fooled an earlier run);
  * confusion matrix, predicted-vs-reference verdict mix (mode-collapse check), answer-health
    bars (parsed / unparseable / generation-error with counts), and sample raw outputs.
* `kd_serve.score_endpoint(..., return_errors=True)` captures per-row generation errors
  (invoke exception or empty response) **distinctly** from valid-but-unparseable answers, so
  the diagnostic can separate "endpoint broken" from "model rambled". Backward compatible
  (default still returns `list[str]`).

### 4.7 Serving (`kd_serve.py`)
* LoRA students are served on the **DJL-LMI** container (vLLM backend) as a **Base inference
  component + Adapter inference component**: one endpoint hosts the base model (base IC) with
  LoRA enabled, and each trained student is attached as its own adapter IC, invoked by
  component name. This is the same serving path stage 4 uses, so A, B and SeqKD are all served
  identically. (TGI could not serve the r=16 LoRA over `q/k/v/o_proj`; the LMI/vLLM path can.)
* `deploy_base_endpoint(...)` sets `OPTION_ENABLE_LORA=true`, `OPTION_MAX_LORA_RANK`,
  `OPTION_MAX_LORAS`, `OPTION_TENSOR_PARALLEL_DEGREE`; `attach_adapter(...)` adds each adapter
  IC from its `model.tar.gz`. The offline approach attaches all k adapters to one base and scores each by
  component name, so the base model loads once for the whole sweep.
* Deploy timeouts are explicit (provision/startup 900s, download 600s) to bound the LMI
  container's model-download + load phases.

### 4.8 Verdict extraction + eval prompting (S4-08) — robust parsing, no retrain
* **Prompt render matches training.** Eval prompts are built with the student's own chat
  template (`kd_serve.chat_template_renderer`, `apply_chat_template(add_generation_prompt=True,
  enable_thinking=False)`) so the instruct-tuned student emits its trained answer rather than
  rambling. A **format hint** (opt-in `format_hint=` arg) is appended to the last user turn —
  *not* injected as a system role, so message roles stay identical to training — reminding the
  model to end with exactly one canonical token (`good_fit` / `partial_fit` / `poor_fit`).
* **Parser reads the model's words, tolerant of drift.** `kd_eval.extract_verdict` anchors on
  the `Verdict:` / `Final Verdict:` marker line and accepts separator/case/markdown variants
  ("Good Fit", "good-fit", "**good_fit**"), normalizing to the canonical label; it falls back
  to the last bare mention only when no marker is present. It is **not** an emoji/marker
  mapping — a stray ✅/❌/⚠️ (which the training targets use as per-attribute markers) is never
  read as a verdict.
* **Token budget sized to the reasoning.** The trained targets run ~400–900 tokens and commit
  the verdict on the LAST line, so a 512-token eval budget truncated the answer before the
  verdict. Both A and B score at `max_new_tokens=1024`, `temperature=0.0`, under the identical
  render + hint, keeping the A-vs-B comparison apples-to-apples.
* **Impact:** these three changes together dropped the eval UNPARSEABLE rate from ~93% to
  ~1–3% with **no retraining** — a serving/parsing fix, not a data or model fix.

## 5. Decision log

| ID | Decision | Rationale | Status |
|---|---|---|---|
| S4-01 | Read `teacher_hf_id` for the HF-loaded teacher | This stage loads weights via HuggingFace; the Bedrock id stage 2 selected with is invalid for `from_pretrained`. | accepted 2026-09-15 |
| S4-02 | `wait=False` launches + a status-poller cell | An expensive job shouldn't block the notebook; the poller gives live status without blocking and surfaces failure reasons. | accepted 2026-09-15 |
| S4-03 | pip-retry env on every job (`PIP_RETRIES`, `PIP_DEFAULT_TIMEOUT`) | A dropped download (`IncompleteRead`) killed a launch during requirements install; retry env survives a transient blip. Same requirements otherwise proven good (B jobs Completed). | accepted 2026-09-15 |
| S4-04 | Per-arm eval diagnostic + generation-error capture, rendered before Compare | Previously each arm printed only an accuracy number, so a broken endpoint looked identical to a bad model. The diagnostic leads with a gen-error alarm and separates errored / unparseable / parsed. | accepted 2026-09-15 |
| S4-05 | Custom `ModelTrainer` path, not managed SFTTrainer | Logit KD needs a custom KL loss and (for A) the teacher in the training loop; neither fits the managed path. | accepted |
| S4-06 | Top-k sweep from a single precompute (approach B) | Precompute a generous k once, truncate per train — the whole quality-vs-k curve costs one teacher run. | accepted |
| S4-07 | live/offline split into separate notebooks during experimentation | Independent kernel state and cost/attention; recombined for the write-up once results land. | accepted |
| S4-08 | Fix unparseable eval outputs via robust parsing + format hint + adequate token budget (not retraining) | Eval showed ~93% UNPARSEABLE. Root cause was threefold: the student naturalizes `good_fit`→"Good Fit" under chat formatting; the parser required the exact underscore token; and a 512-token budget truncated the ~400–900-token reasoning before the verdict line. Marker-anchored tolerant parsing (reads the model's words, not emoji markers), an opt-in verdict format hint on the user turn, and `max_new_tokens=1024` dropped the rate to ~1–3% with no retrain. Applied identically to A and B. | accepted 2026-09-16 |
| S4-09 | Serve on DJL-LMI as Base IC + Adapter IC, not TGI | The r=16 LoRA over `q/k/v/o_proj` could not be served by TGI; the LMI/vLLM path serves it, and hosting one base with per-arm adapter ICs lets approach B's whole k-sweep share a single base load. Same serving path as stage 4 (SeqKD). | accepted 2026-09-16 |
| S4-11 | Keep the eval repetition penalty LIGHT (`repetition_penalty=1.1`, no `frequency_penalty`), and broaden the verdict parser to accept "Final token/decision/answer/output" commit lines | A re-run of B came back ~98% UNPARSEABLE again despite S4-08. Diagnosis (measured on the live k128 endpoint, not assumed): (1) training was healthy — CloudWatch showed loss 2.49→1.36, KD+CE both decreasing, no divergence; (2) the endpoint worked (0 generation errors); (3) the outputs were 6–7.5k-char **word-salad** ("trillion quadrillion…", "Red Orange Purple…") that filled the 1024-token budget and never emitted a verdict. Root cause was the eval's own generation params: a prior fix had escalated to `repetition_penalty=1.6 + frequency_penalty=0.8` to kill repetition loops, but under greedy decoding those penalties push the student off into ever-rarer tokens — causing the degeneration they were meant to prevent. A/B on the endpoint: rp=1.6/fp=0.8 → 0/5 parsed; rp=1.1 → 4/5 parsed with clean answers. A residual ~48%→8% gap was a PARSER gap, not the model: the student (nudged by the format hint) commits on "Final token: `good_fit`" / "**Final decision:** `good_fit`" lines the marker regex didn't recognize. Fix: `GEN_PARAMS = {"repetition_penalty": 1.1}` in the eval cell + extend `kd_eval._MARKER_RE` to the "final token/decision/answer/output" family (still marker-anchored, no false positives on negated/hypothetical prose — regression-tested). Result on 40 live rows: 98% → 8% unparseable, accuracy 0.083 → 0.60. A full 300-row re-run of the B sweep then reached 1–3% unparseable per arm after the parser was further broadened to "Final line:" commits and markdown-italic labels (`_poor_fit_`, via a `(?![a-z0-9])` trailing boundary instead of `\b`). **Applied identically to A and B:** the light `GEN_PARAMS` is set in BOTH notebooks' eval cells, and the parser lives in shared `kd_eval.py` so both arms get it automatically. NOTE: a separate small data-side issue remains — some stage-2 teacher completions don't end in a parseable verdict, so a few REFERENCE labels are null (tracked with S4-R5's v2-dataset item). | accepted 2026-09-18 |
| S4-10 | Training-job capacity is an ordered **instance preference list**, not a single instance type | GPU on-demand capacity is the recurring launch failure (the notebooks already carry an InsufficientInstanceCapacity history — see stage-3 D-31/`STUDENT_INSTANCE`). [Instance preference lists](https://aws.amazon.com/blogs/machine-learning/announcing-instance-preference-lists-for-amazon-sagemaker-ai-training-jobs/) let a single `ModelTrainer` job name up to 5 acceptable types in priority order; SageMaker launches the first with capacity, replacing manual retry loops. Applies to the `ModelTrainer` (SageMaker Training Jobs) path ONLY — approach A (`trainer_A`), the approach-B precompute job, and each approach-B sweep sub-job. **Out of scope:** stage-3 SeqKD's serverless `SFTTrainer` (no instance type at all) and the inference endpoints (which already have their own capacity-aware `InstancePool` priority, unrelated to training jobs). `kd_common.make_trainer` takes an ordered `instance_preferences` list (XOR the legacy single `instance_type`); each entry is `(instance_type, reserved_capacity_arn)` where the reserved-capacity (Flexible Training Plan) ARN defaults to `None` (on-demand) — a bare string or a `(type, int)` compute-equivalency tuple are also accepted. **The declared priority order is preserved as-is** — reserved entries are NOT auto-promoted ahead of on-demand, because on-demand of a newer/faster type can legitimately be preferred over an older reservation; place a reserved entry wherever you want it in the list and SageMaker launches on the first entry (in that order) with capacity. The notebooks declare `INSTANCE_PREFERENCES_A` = `[(g6e.12xlarge, RESERVED_CAPACITY_ARN), (p4d.24xlarge, None), (p5.48xlarge, None)]` (co-resident 32B teacher + student; same list drives the B precompute) and `INSTANCE_PREFERENCES_B` = `[(g5.2xlarge, None), (g6.2xlarge, None), (g6e.2xlarge, None)]` (student-only sweep sub-jobs), with a single `RESERVED_CAPACITY_ARN = None` knob at the top of each config cell that attaches to the priority-1 entry when set. **SDK requirement + a validation rule:** the feature needs a current SageMaker SDK that ships `sagemaker.core.shapes.InstancePreference` (verified working on 3.22.1 after `pip install --upgrade sagemaker`; the older 3.21.0 in the base image did not expose it). `make_trainer` feature-detects the class (`SUPPORTS_INSTANCE_PREFERENCES`) and, on an SDK that lacks it, falls back to the first preference as a single-instance job with a printed notice. The SDK enforces that when the top-level `Compute.instance_count` is unset, **every** preference must set its own `instance_count`; `make_trainer` handles this by passing the top-level `instance_count` (default 1) for bare-string lists and omitting it only when every entry carries its own count (compute-equivalency lists). | accepted 2026-09-18 |

## 6. Configuration reference

| Knob | Where | Notes |
|---|---|---|
| `INSTANCE_PREFERENCES_A` | A config cell | ordered instance **preference list** (≤5) for approach A; each type must hold the 32B teacher + 1.7B student. Default `[ml.g6e.12xlarge, ml.p4d.24xlarge, ml.p5.48xlarge]` (S4-10) |
| `INSTANCE_PREFERENCES_B` / `INSTANCE_PREFERENCES_PRECOMPUTE` | B config cell | preference lists for the student-only sweep sub-jobs (`[ml.g5.2xlarge, ml.g6.2xlarge, ml.g6e.2xlarge]`) and the big precompute box (same list as A) |
| `RESERVED_CAPACITY_ARN` + preference shape | A & B config cells | each preference entry is `(instance_type, reserved_capacity_arn)`, ARN defaulting to `None` (on-demand). Set the single `RESERVED_CAPACITY_ARN` knob to attach a Flexible Training Plan to the priority-1 entry. The list is tried in the **order declared** — reserved entries are not auto-promoted, so you can rank on-demand ahead of a reservation. Replaces the old per-job `TRAINING_PLAN_ARN_*` scalars (S4-10) |
| `CONTAINER_ENV` | config cells | HF transfer flag + PIP_RETRIES=5 + PIP_DEFAULT_TIMEOUT=60 |
| `PRECOMPUTE_TOP_K` / `SWEEP_TOP_K` | B config cell | store-once k=128 / compare k ∈ {8, 128} |
| `--kd-alpha`, `--temperature` | hyperparameters | KD weight (0.8), softmax temperature (2.0) |
| `TEARDOWN_AFTER` | eval cells | tear endpoints down after scoring (bounded cost) |
| `VERDICT_FORMAT_HINT` | eval cells (A & B) | reminder appended to the user turn to emit the canonical `good_fit/partial_fit/poor_fit` token; passed as `chat_template_renderer(..., format_hint=)` |
| `max_new_tokens` | eval `score_endpoint` (A & B) | 1024 — sized above the ~400–900-token trained reasoning so the verdict line is not truncated |
| `INFERENCE_INSTANCE_POOLS` / `ENDPOINT_RESERVATION_ARN` | config cells | LMI base-endpoint instance-pool priority / reserved-capacity ARN |
| `ENDPOINT_PROVISION/STARTUP/DOWNLOAD_TIMEOUT_S` | config cells | bound the LMI provision (900) / startup (900) / model-download (600) phases |

## 7. Repository layout

```
01 - Logit-KD Starter.ipynb   overview/index (launches nothing)
03 - Logit-KD Live.ipynb            live: co-resident live-teacher job
02 - Logit-KD Precompute.ipynb      offline: precompute once + k=8/k=128 comparison
src/train.py                        student trainer; --logit-source {live,precomputed}, KL loss
src/precompute_teacher_logits.py    approach B: run teacher once, store top-k logits
src/requirements.txt                HF stack + peft/hf_transfer, pinned
data/                               train/val/test.jsonl projected from dataset.jsonl (gitignored)
results/                            per-arm eval records (gitignored)
SPEC.md                             this file
README.md                           user-facing overview
../shared/  kd_common.py (ModelTrainer builder, job_facts, _jobs_by_prefix),
            kd_serve.py (DJL-LMI deploy_base_endpoint/attach_adapter/score_endpoint[return_errors]/
                         teardown; chat_template_renderer[format_hint]),
            kd_eval.py (extract_verdict [marker-anchored, tolerant], verdict_metrics, persist/load),
            seqkd_utils/report.py (plot_arm_eval, wilson)
../2-teacher-student-selection/data/  dataset.jsonl, teacher_config.json (teacher_id + teacher_hf_id)
```

## 8. Constraints and assumptions

* Teacher/student must share a vocabulary for logit KD to be valid — verified for Qwen3-32B ↔
  Qwen3-1.7B (vocab 151643). Swapping in a cross-family teacher would need vocab projection
  (out of scope).
* The live approach needs a big reserved box; treat teacher memory/sharding as the first thing to
  validate on real hardware.
* **One shared teacher across techniques (root P-03).** Logit-KD and SeqKD distil from the
  SAME teacher recorded in `teacher_config.json` (currently Qwen3-32B, per stage-2 S2-14), so
  the SeqKD-vs-logit comparison reflects the *method*, not the teacher. The earlier
  "32B-logit vs 235B-SeqKD" mismatch is **retired** — it predated the single-teacher pipeline.
  (A separate two-teacher *size* study varies the teacher deliberately and runs the WHOLE
  pipeline per teacher; it does not mix teachers within one comparison.)

## 9. Open risks and gaps

| ID | Risk | Mitigation / next step |
|---|---|---|
| S4-R1 | Live approach end-to-end not yet confirmed on clean hardware | Scripts CPU-unit-tested and B sweep Completed; validate the live approach's co-resident teacher memory/sharding on the reserved box. Transient pip failures now mitigated (S4-03). |
| S4-R2 | ~~Teacher-mismatch vs SeqKD~~ (RESOLVED) | Retired by root P-03 / stage-2 S2-14: SeqKD and logit-KD now distil from the SAME teacher (`teacher_config.json`), so the method comparison is confound-free. No separate 32B SeqKD arm is needed. |
| S4-R3 | Single-judge eval (shared with SeqKD) | Reuses the SeqKD judge/human-review harness; validate judge-vs-human (root R-01). |
| S4-R4 | Small eval n → wide intervals | Compare uses Wilson intervals; A-vs-best-B gap must clear the interval before it's called real. |
| S4-R5 | Verdict is parsed positionally from free text (v1) → **ADOPTED v2 `<verdict>` tag** | S4-08/S4-11 made v1 parsing robust without retraining, but the free-text verdict kept producing an unparseable tail (naturalized labels, relocated "Final Line:" commits, inline-sentence commits, truncation before the verdict). RESOLVED by the v2 dataset (root P-13, stage-2 S2-07): `TEACHER_SYS` now emits `<verdict>…</verdict>` as the final line, `kd_eval.extract_verdict` parses ONLY that tag (the v1 marker/positional parser was removed — no fallback, since all data is regenerated with the tag; it strips `<think>` first), and `kd_eval.split_verdict` cleanly separates reasoning from verdict for isolated reasoning scoring. Kept LAST (reasoning-first). **Requires regenerating teacher targets and retraining all arms — see the runbook below.** |
| S4-R6 | Instance preference lists require a current SageMaker SDK in the notebook kernel | The base image shipped SDK 3.21.0, which does NOT expose `sagemaker.core.shapes.InstancePreference` — on it `make_trainer` runs the single-instance fallback (first preference only). Verified fix: `pip install --upgrade sagemaker` brings 3.22.1, which DOES expose the class and the `Compute.instance_preferences` field; after the upgrade `kd_common.SUPPORTS_INSTANCE_PREFERENCES` is `True` and the full list is used. The kernel's SDK (not the training container's `requirements.txt`) is what matters, since `ModelTrainer`/`Compute` are built at submission time. Mitigation: run the upgrade in the environment before launching, or confirm the printed preference list shows all types (not the fallback notice). Note the upgrade bumps `botocore` to 1.43.97, which trips an `aiobotocore<1.43.57` pin warning — cosmetic for this workflow, but pin/verify if aiobotocore is used elsewhere. |
