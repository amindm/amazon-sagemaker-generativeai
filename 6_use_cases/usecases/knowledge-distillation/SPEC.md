# Knowledge Distillation Pipeline — root spec

Pipeline-level source of truth. Owns the **cross-stage contracts**: how stages connect,
the shared dataset schema and per-technique projection, teacher selection, and the
decision log for pipeline-wide choices. Method-level detail lives in each stage's own
`SPEC.md` (see §6).

## 1. Objective

Distill a large teacher LLM into a small, deployable student for retail appliance
fit-for-purpose reasoning (`good_fit` / `partial_fit` / `poor_fit` with reasoning), and
compare two distillation techniques — **sequence-level (SeqKD)** and **logit-based
(logit-matching)** — on equal footing (same data, same teacher).

## 2. Stages and contracts

Each stage is a folder of notebook(s) that reads upstream artifacts and writes its own.

### Stage 1 — Data prep (`1-data-prep/`)
- **In:** raw appliance records + shopper-need definitions.
- **Out:** `prompts.jsonl` — the problem instances, one per line:
  `{prompt_messages, target_verdict, meta}`.
- **Contract:** defines the *problem set* every technique is measured on. No teacher
  involved yet. `target_verdict` is the INTENDED class used to steer generation; the
  authoritative `reference_verdict` (the eval ground truth) is set by the chosen teacher
  in stage 2.

### Stage 2 — Teacher + student selection (`2-teacher-student-selection/`)
- **2a-teacher.ipynb:** teacher A/B selection -> `teacher_config.json` + `dataset.jsonl`.
- **2b-student.ipynb:** student selection -> `student_config.json`; ALSO deploys the ONE shared
  base endpoint and benchmarks the untuned `baseline` + `teacher-ceiling` to `../results` (P-17).
- **In:** `1-data-prep/prompts.jsonl`.
- **Out:**
  - `candidates.jsonl` — every candidate teacher's reasoning per prompt (**all retained**
    as selection evidence; reproducible/inspectable).
  - `teacher_config.json` — the **chosen** teacher (Bedrock model id, the equivalent
    HuggingFace repo id `teacher_hf_id` for stages that load the weights, tokenizer-compat
    result, rationale). Single source of truth for stages 3 and 4.
  - `dataset.jsonl` — the completed **superset** dataset (see §3): prompts + reference +
    the **winner** teacher's reasoning only.
  - `dataset.train.jsonl` / `dataset.val.jsonl` / `dataset.test.jsonl` — the **canonical
    75 / 10 / 15 split (stratified by verdict)** of the superset, produced ONCE here (seed=13) so every downstream
    stage consumes the identical split and no stage re-splits (see decision P-12).
- **Contract:** generating reasoning *is* the selection evidence — a teacher is assessed by
  the reasoning it produces on the stage-1 prompts. Exactly one teacher is chosen and used
  by both downstream techniques.

### Stage 3 — SFT labels-only baseline (`3-sft-labels/`)
- **In:** `dataset.jsonl` (projects `prompt_messages`; target reduced to the verdict line only),
  `student_config.json`.
- **Out:** labels-only fine-tuned student + eval, persisted as `technique="sft-labels"`.
- **Contract:** the NO-DISTILLATION baseline — plain SFT on the bare verdict, no teacher reasoning
  or distribution. The control every KD technique must beat (root P-16). Its own stage because it
  is not a SeqKD sub-arm; the SFT-vs-KD comparison lives in stage 7's consolidated Compare.

### Stage 4 — Sequence KD (`4-sequence-kd/`)
- **In:** `dataset.jsonl` (projects `prompt_messages` + `teacher_reasoning`),
  `teacher_config.json`.
- **Out:** SeqKD-distilled student + eval (reports its OWN performance vs untuned base + teacher).
- **Contract:** trains the student on the teacher's generated reasoning text (SFT on reasoning).

### Stage 5 — Logit KD (`5-logit-kd/`)
- **In:** `dataset.jsonl` (projects `prompt_messages`; **ignores** `teacher_reasoning`;
  uses `reference_verdict` for eval), `teacher_config.json`.
- **Out:** logit-distilled student(s) (live co-resident teacher, offline precomputed
  top-k + sweep) + eval + live-vs-offline comparison.
- **Contract:** distills from the teacher's next-token distribution, not its text.

### Stage 6 — On-policy KD / GKD (`6-on-policy-kd/`)
- **In:** `dataset.{train,val,test}.jsonl` (projects `prompt_messages`; the completion span is used
  only on off-policy mixture steps; `judge_verdict` for eval), `teacher_config.json`.
- **Out:** on-policy-distilled student + eval, persisted as `technique="onpolicy-kd"`, arm `on-policy`.
- **Contract:** the student generates its own completions (rollouts); the **co-resident live teacher**
  scores those tokens; the loss is a divergence (default reverse-KL) on the student's own samples.
  Framed as **GKD** — `lambda-onpolicy` mixes on-/off-policy, with λ=1 pure on-policy and λ=0 ==
  stage-5 live — so it is a strict superset of stage 5. On-policy sequences are unknown until
  generated, so there is **no precompute path**: the teacher must be live/co-resident (same box as
  stage-5 live). Reuses the shared data projection, `ModelTrainer` builder, judge, serving and
  results path verbatim; only the rollout + on-policy divergence (`src/train.py`) are new.

### Stage 7 — Consolidated comparison (`7-compare/`)
- **In:** every technique's per-arm record from the shared `results/` (written by 2b, 3, 4, 5, 6).
- **Out:** the cross-technique scorecard/plots (SFT vs SeqKD vs logit live/offline, against baseline
  + teacher ceiling), all scored vs the judge ground truth (P-18). Read-only — runs no models.
- **Contract:** the ONE consolidated view; it is cross-technique, not logit-specific, so it is its
  own stage rather than a logit-KD notebook. Offers teardown of the shared base endpoint (P-17).

## 3. Shared dataset schema

One canonical file, `dataset.jsonl`, is the superset consumed by all techniques. Each
technique **projects** the fields it needs; unused fields are ignored, never duplicated.

```json
{
  "prompt_messages":   [ {"role": "user", "content": "<product record + shopper need + ask>"} ],
  "reference_verdict": "good_fit | partial_fit | poor_fit",
  "teacher_reasoning": "<chosen teacher's reasoning + verdict>",
  "meta":              { "record_id": "...", "source": "...", "candidates_ref": "candidates.jsonl" }
}
```

| Field | SeqKD | Logit KD |
|-------|-------|----------|
| `prompt_messages` | ✅ input | ✅ input |
| `teacher_reasoning` | ✅ SFT target | ❌ ignored (distills from logits) |
| `reference_verdict` | eval | ✅ eval ground truth |
| `meta` | provenance | provenance |

Stage 1 emits `prompts.jsonl` with `prompt_messages` + `target_verdict` (intended class) +
`meta`; stage 2 sets the authoritative `reference_verdict` (chosen teacher's verdict) and
folds the winner's `teacher_reasoning` in to produce `dataset.jsonl`. All
candidate reasonings are kept separately in `candidates.jsonl` (not in the training set).

## 4. Teacher selection criteria

- Candidate teachers generate reasoning on the stage-1 prompts.
- Assess reasoning quality (soundness of the good/partial/poor calls, grounding, no
  bluffing) — the same qualities the student must inherit.
- **Tokenizer compatibility is required for logit KD and on-policy KD** (not for the choice):
  teacher and student must share a vocabulary/tokenizer for any technique that compares per-token
  distributions. Since P-20 this is a **per-technique gate**, not a gate on the teacher choice —
  a cross-family pair (e.g. a GPT-OSS teacher with a Qwen3 student) still runs SFT-labels and
  SeqKD; stages 5/6 stop with the reason (`student.technique_support`).
- Exactly **one** teacher is chosen and recorded in `teacher_config.json`.

## 5. Cross-stage decisions (decision log)

| ID | Decision | Rationale |
|----|----------|-----------|
| P-01 | 4-stage pipeline (data-prep / teacher / seqkd / logit) | Stages 1–2 were duplicated/embedded inside both method notebooks; splitting them makes data + teacher shared and the method comparison clean. |
| P-02 | One dataset, superset schema, per-technique field projection | Guarantees both techniques train/eval on identical problem instances; avoids per-method data drift. |
| P-03 | Single teacher for both techniques (chosen in stage 2) | Removes teacher-capacity as a confound; a SeqKD-vs-logit gap reflects method, not teacher. Retires the earlier 235B-SeqKD-vs-32B-logit mismatch caveat. |
| P-04 | Teacher-generated reasoning lives in stage 1/2 (not stage 3) | Generating reasoning *is* the teacher-selection evidence; the winner's reasoning then serves as SeqKD's shared training target. |
| P-05 | Keep all candidate generations, train only on winner | All candidates retained (`candidates.jsonl`) for reproducible selection; training set carries only the chosen teacher's reasoning for a clean single target. |
| P-06 | `shared/` modules imported via `sys.path.insert(0,"../shared")` bootstrap | Simplest mechanism; no install step; keeps `shared/` a plain folder. Bootstrap sits with the autoreload magics in each notebook's first cell. |
| P-07 | Root SPEC + per-stage SPECs | Keeps each doc to a manageable scope; root references stage specs. |
| P-08 | Teacher recorded with BOTH a Bedrock id and a HuggingFace id (`teacher_hf_id`) | Stage 2 selects via Bedrock (a Bedrock model id); stages that load the teacher's weights (stage 4 logit KD) need the HuggingFace repo id. The mapping lives in `2-teacher-student-selection/teacher.py` (`BEDROCK_TO_HF`); passing a Bedrock id to `from_pretrained` raises HFValidationError. |
| P-09 | Generated pipeline data is never committed | All produced artifacts (prompts/candidates/dataset/train/eval jsonl, judge reports, `teacher_config.json`, run manifests, `results/`) are `.gitignore`d and regenerated by running the notebooks; only source (code, notebooks, specs) is tracked. |
| P-10 | Notebook markdown is a plain-language, guided customer walkthrough | Each stage notebook opens with a "what this stage does and why" intro, defines key terms once on first use, uses light analogies, and numbers sections as a Step-N walkthrough — while preserving full technical depth. The audience is practitioners reusing the notebooks, not only the authors. |
| P-11 | Verdict is read from free-text output by a shared, drift-tolerant parser; eval prompts are rendered with the student's chat template | Both techniques judge the student on the same task, so `kd_eval.extract_verdict` and `kd_serve.chat_template_renderer` are shared: eval prompts use the trained chat template (so instruct students answer instead of rambling), and the parser anchors on the `Verdict:`/`Final Verdict:` line and tolerates the label drift chat formatting causes ("Good Fit" → `good_fit`), without mapping emoji markers. A single source of truth keeps stages 3 and 4 scored identically. See `5-logit-kd/SPEC.md` S4-08; a v2 dataset should make the verdict structurally explicit (delimiter/sentinel, kept last). |
| P-12 | One canonical train/val/test split (75 / 10 / 15, stratified by verdict), produced ONCE upstream in stage 2 | Every stage must train/validate/test on the identical split or the cross-technique comparison is confounded. Stage 2 splits the superset once (seed=13, stratified by verdict so every class incl. minority poor_fit is proportionally represented) into `dataset.{train,val,test}.jsonl`; stages 3 and 4 only PROJECT those files into their formats — no stage re-splits (which would risk drift from duplicated split logic). **val** is watched during training for a held-out loss curve (the overfitting/repetition signal); **test** is the disjoint slice every arm's accuracy is scored on. Replaces the earlier per-notebook 85/15 split that reused one eval set for both validation and test. |
| P-13 | v2 dataset: the verdict is structurally explicit — `<verdict>…</verdict>`, kept LAST (reasoning-first) | The v1 free-text verdict (anticipated by P-11's closing note) was recovered positionally from prose, which was brittle and produced a long unparseable tail once instruct students naturalized/relocated/truncated the label. Stage-2 `TEACHER_SYS` now ends every trace with `<verdict>good_fit</verdict>` (or partial/poor) as the final line, so the label is unambiguous in the shared `teacher_reasoning` — hence in SeqKD's SFT target and logit-KD's eval reference alike. `kd_eval.extract_verdict` parses ONLY the `<verdict>` tag (no positional/free-text fallback — the v1 tolerant-marker parser was removed, since all data is regenerated with the tag; an output without a well-formed tag is honestly unparseable); it strips any Qwen `<think>` block first so a verdict-like token in internal reasoning is never read. `kd_eval.split_verdict` returns `(reasoning_without_tag, verdict)` (both `<think>` and `<verdict>` removed) so the reasoning is judged without label leakage. Kept LAST so the answer still conditions on the reasoning (verdict-first would make the trace a post-hoc rationalization). Distinct from the Qwen `<think>` scratchpad, which is stripped at generation and disabled at inference. **Adopting this requires regenerating stage-2 targets and retraining all arms** (SeqKD + logit live/offline) — see the runbook in `2-teacher-student-selection/SPEC.md`/`5-logit-kd/SPEC.md` S4-R5. |
| P-14 | The JUDGE is a SHARED layer tied to the judge, not to a technique — canonical prompts + model ids live in `shared/kd_eval.py`, imported by every stage | Judge prompts had drifted: stage 2 defined them in `teacher.py`, SeqKD redefined its own `REASON_JUDGE_SYS` inline, and they diverged (e.g. the S2-10 applicability clause was in one, missing in another). A judge is a property of the judging layer, not the technique it grades, so a swap or rubric edit must happen in ONE place. `kd_eval.py` now owns `JUDGE_MODEL_ID` (Sonnet, reasoning-QUALITY), `VERDICT_JUDGE_MODEL_ID` (GPT-6-sol, verdict-CORRECTNESS; S2-10), `VERDICT_JUDGE_SYS`, and `QUALITY_JUDGE_SYS` (the evidence-array reasoning-quality judge, carrying the applicability clause). `teacher.py` re-exports these (its stage-2 five-axis selection `JUDGE_SYS` stays local — different schema/purpose). Every judge call routes through `bedrock.judge_chat(<model_id>, …)`, which dispatches to the right chat fn by model family (GPT/Claude/Qwen), so changing the judge is a one-id change with no call-site edits. |
| P-15 | Techniques self-report to a SHARED results root; the Compare notebook is the ONE consolidated cross-technique view (SFT vs KD) | Each technique's notebook shows technique-scoped detail; Compare consolidates *everything that ran* onto shared axes. Every arm is measured through the ONE shared reasoning-quality path (`kd_eval.judge_answers` + `quality_rollup`, same `QUALITY_JUDGE_SYS`, same DETERMINISTIC `extract_verdict` for the verdict so accuracy is never contaminated by the judge's own reading) and persisted via `persist_result(..., technique=…)` into the shared repo-root `results/`. Compare loads every arm across techniques and reports verdict accuracy + per-class recall + reasoning-quality axes, grouped by technique. Techniques are distinct: **sft-labels** (supervised fine-tuning on labels only — the no-distillation baseline), **seqkd**, **logit-kd-live** (full-distribution), **logit-kd-offline** (k=8 vs k=128), plus **baseline** (untuned) and **teacher-ceiling** references — so the headline question (does distillation beat plain SFT, and which KD?) is answered on equal footing. Reasoning-quality is judged on EVERY arm (a wider offline k-sweep found accuracy + reasoning insensitive to k, so the offline arms were trimmed to k=8/k=128 and both are judged); Compare still tolerates arms without a quality block. Compare declares no winner — it surfaces the facts (per project convention). |
| P-16 | Labels-only SFT is its OWN stage (stage 3, `3-sft-labels/`), extracted from SeqKD; SeqKD (now stage 4) reports only its own performance | Supervised fine-tuning on the bare verdict is the no-distillation BASELINE the KD techniques must beat — it has nothing to do with sequence-level KD, so bundling it inside the SeqKD notebook conflated a control with a technique. Extracting it makes each stage exactly one technique and lets the consolidated stage-7 Compare (its own stage) present a clean **SFT vs KD** study (sft-labels vs seqkd vs logit-kd-live vs logit-kd-offline, against the untuned baseline + teacher ceiling). Stages renumbered: SFT=3, SeqKD=4, logit-KD=5, on-policy-KD=6, Compare=7 (Compare is its own stage — it is cross-technique, not logit-specific, and runs last to consolidate every arm). The SFT notebook is self-contained (own data projection, SFTTrainer with the SAME student+hyperparameters as SeqKD so only the TARGET differs, own endpoint, shared judge path, persist technique=sft-labels to the shared ../results). SeqKD's report drops the labels-only 'control' framing and shows seq-KD vs untuned base vs teacher ceiling; its D-11 (labels-only=primary baseline) is superseded here. |
| P-17 | ONE shared base endpoint (stage 2b deploys; techniques attach adapters; Compare tears down). The untuned base + teacher-ceiling are benchmarked in 2b. | Every technique fine-tunes the SAME base student and produces a LoRA adapter, and adapters are SageMaker inference components — so only one base endpoint is ever needed: the base model loads once, each technique attaches its adapter IC and invokes by name. Stage **2b** (student selection) deploys the shared endpoint (max_loras sized for all technique adapters), benchmarks the **untuned base** (technique=`baseline`) and the **teacher-ceiling** (Bedrock, technique=`teacher-ceiling`) through the shared judge path, and records `base_endpoint_name`/`base_ic_name` in `student_config.json`. Stages 3/4/5/6 read that and ATTACH (no own base deploy, no teardown). The stage-7 Compare notebook offers a single teardown-or-keep of the shared endpoint. This fixes two things: (a) the untuned base is now benchmarked INDEPENDENTLY (it was previously only a SeqKD side-arm, so it vanished if SeqKD wasn't run), and (b) N-endpoints-per-technique waste collapses to one. Strict contract: 2b must run first (it owns the endpoint); a stage that can't find `base_endpoint_name` asserts with a clear message. | accepted 2026-09-24 |
| P-19 | On-policy KD is its OWN stage (`6-on-policy-kd/`), framed as GKD (a `lambda-onpolicy` knob), teacher live/co-resident only | On-policy distillation trains the student on ITS OWN sampled sequences (teacher scores the student's tokens), closing the exposure-bias gap that SeqKD and off-policy logit KD both carry — a distinct technique, so its own stage and its own arm (`technique="onpolicy-kd"`). Framing it as GKD makes it a strict superset of stage-5 live (λ=0 reproduces stage 5), so the comparison is clean and the arm is cheap to add: it reuses the shared data projection, `ModelTrainer` builder, judge, serving and results path, and self-reports to the shared `results/` like every other technique (Compare picks it up by `technique`). The one structural constraint: on-policy sequences are unknown until the student generates them, so there is NO precompute path — the teacher must be co-resident (stage-5-live box: p4de-class for 32B, p5-class for 235B). Switching teacher is a config change (teacher_hf_id + instance list), not a code change. | accepted 2026-09-30 |
| P-18 | Every arm is scored against the JUDGE'S labels (ground truth for the task), NOT the teacher's `reference_verdict` | The judge is the ground truth for the fit-for-purpose task; the teacher is only the teaching *mechanism*. Scoring students against `reference_verdict` (the teacher's own verdict) would measure imitation fidelity, not task correctness, and would make the teacher-ceiling circular (teacher graded on its own labels ≈100%). So stage 2a persists the independent judge's verdict as `judge_verdict` on every dataset row (alongside `reference_verdict`, which is RETAINED as the SFT/SeqKD training TARGET — students still train to imitate the teacher). Every eval — baseline (2b), teacher-ceiling (2a), SFT, SeqKD, logit live/offline — builds its REFS from `judge_verdict`, so the consolidated Compare reads all arms on ONE ground-truth reference: how correct at the task, judged by the same arbiter. | accepted 2026-09-24 |
| P-20 | Teachers and students may come from different model FAMILIES; validity is a PER-TECHNIQUE gate (`student.technique_support` / `require_technique`), not a gate on the teacher choice. First non-Qwen pair: **GPT-OSS-120B** teacher (`openai.gpt-oss-120b-1:0`, Bedrock — same generation path as the Qwen teachers) and **GPT-OSS-20B** student (`openai/gpt-oss-20b`, JumpStart `openai-reasoning-gpt-oss-20b`). | Text-only techniques (SFT-labels, SeqKD) train on the teacher's verdict/reasoning TEXT and work across families. Logit KD and on-policy KD compare teacher and student per-token distributions over the same token ids, so they need ONE tokenizer — verified: gpt-oss-20b == gpt-oss-120b vocab (200019), Qwen3-1.7B == Qwen3-235B (151669), and the two families differ. The gate separates two reasons: **invalid** (cross-family) vs **not yet supported** (same-family GPT-OSS: the stage-5/6 custom scripts load bf16 and LoRA-target Qwen's per-projection MLP; GPT-OSS ships MXFP4 MoE with fused experts). 2b annotates each student with its techniques against the 2a teacher and writes `allowed_techniques` to `student_config.json`; stages 5/6 re-check against the pair they actually load (stage 6 has its own `TEACHER_PRESET`) and raise before launching. Compare shows only the arms that ran. Reasoning scratchpads are stripped by ONE shared function (`bedrock.strip_reasoning`) for Qwen `<think>`, Bedrock GPT-OSS `<reasoning>`, and raw Harmony `analysis`/`final` channels; Harmony students render eval prompts at `reasoning_effort="low"`. GPT-OSS-120B uses the default `TEACHER_SYS` rubric (smoke test only — calibrate per S2-10 if its 2a verdict mix collapses). | accepted 2026-10-28 |

## 6. Stage specs

Method-level detail (thresholds, per-method decisions, results logs) lives in each stage.
All six stages carry their own `SPEC.md`:

- `1-data-prep/SPEC.md` — how the shared problem set (`prompts.jsonl`) is built (grounding,
  record screening, the tension/persona need design).
- `2-teacher-student-selection/SPEC.md` — teacher selection (candidate audition, five-axis judge, collapse
  gate, the Bedrock→HF id mapping, the selection visual, the teacher-override + size-study decision).
- `3-sft-labels/SPEC.md` — the labels-only SFT baseline (data projection to bare-verdict targets,
  the shared student + hyperparameters, eval through the shared judge path).
- `4-sequence-kd/SPEC.md` — the SeqKD engineering spec (teacher-generation/filtering/
  training/eval detail, decision log, results log).
- `5-logit-kd/SPEC.md` — the logit-KD spec (live/offline approaches, KL loss, top-k comparison, job-launch
  resilience, per-arm eval diagnostics).
- `6-on-policy-kd/SPEC.md` — the on-policy/GKD spec (student rollouts, on-policy divergence, the λ
  mixture, live-teacher-only constraint, instance sizing).
- `7-compare/SPEC.md` — the consolidated cross-technique comparison (what it reads from the shared
  results root, the scorecard/plots, the endpoint teardown).

Look here (root) for how stages connect; look at a stage spec for how that stage works.

## 7. Environment

Account/region and infra conventions are recorded per stage where they apply (training
images, instance types, training-plan ARNs are set in-notebook per stage). For the stages
that launch **SageMaker Training Jobs** (stage 4's `ModelTrainer` path), instance capacity
is an ordered **instance preference list** (up to 5 types, first-with-capacity wins) rather
than a single pinned type — see `5-logit-kd/SPEC.md` S4-10. Stage 3's SeqKD trainer is
serverless (`SFTTrainer`, no instance type) and is unaffected. `shared/`
holds behavior only — no environment constants.
