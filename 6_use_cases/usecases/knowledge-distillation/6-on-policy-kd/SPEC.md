# Stage 6 — On-policy KD (GKD): engineering spec

Scope: the requirements, decisions and risks behind `On-Policy-KD.ipynb` and its training
script `src/train.py`. The pipeline-level contract (how stages connect, the shared dataset
schema, the shared judge, the results root) lives in the **root `SPEC.md`**; this file is the
source of truth for the on-policy *method*.

> **Pipeline context.** Stage 6 of the pipeline. It consumes the same upstream artifacts as
> stages 4/5 — the canonical stage-2 split (`../2-teacher-student-selection/data/dataset.{train,val,test}.jsonl`)
> and `teacher_config.json` — and imports behavior from `../shared/`. It self-reports one arm,
> `technique="onpolicy-kd"`, into the shared repo-root `results/`, which the stage-7 Compare
> consolidates alongside every other technique.

## 1. Objective

Distill the stage-2 teacher into the stage-2 student by **on-policy knowledge distillation**:
the student samples its own completions (rollouts) and the teacher scores *those* tokens, so the
student is trained where it actually puts probability mass — not only on the teacher's fixed text.
This is the one technique in the pipeline that closes the train/inference **exposure-bias** gap
that SeqKD (stage 4) and off-policy logit KD (stage 5) both carry.

Framed as **GKD** (Agarwal et al., 2023) so a single knob spans the family:
`--lambda-onpolicy` is the fraction of steps that use a student rollout. `1.0` = pure on-policy
(the headline arm); `0.0` reproduces stage-5 live (teacher-text forward-KL + hard CE); `0<λ<1`
is the GKD mixture. This makes stage 6 a strict generalization of stage 5, not a parallel copy.

### Non-goals
* No new data, teacher, student, judge, serving or Compare logic — all shared/upstream.
* Not an RL stage: there is no scalar reward and no advantage. The signal is the teacher's
  per-token distribution on the student's samples (distillation), not a reward model.
* vLLM-accelerated rollouts are a listed follow-up, not in this first version.

## 2. Deliverables

| Deliverable | State | Location |
|---|---|---|
| On-policy training script (`--logit-source` is implicitly live; rollout + divergence) | complete | `src/train.py` |
| Pinned training-container deps | complete | `src/requirements.txt` |
| Runnable notebook (configure → upload → launch → watch → eval → health check) | complete | `On-Policy-KD.ipynb` |
| One arm persisted as `technique="onpolicy-kd"`, arm `on-policy` | per run (gitignored) | `../results/` |
| This spec | complete | `SPEC.md` |

## 3. Method

* **Teacher — live/co-resident only.** On-policy sequences are the student's own samples, unknown
  until generated, so there is **no precompute path** (unlike stage 5's offline arm). The teacher
  is loaded in-job via `LiveTeacher` (same as stage-5 live) and does a scoring forward each step.
  This fixes the instance shape: a box that holds teacher + student co-resident (S6-04).
* **Rollout.** On an on-policy step the student generates a completion from the prompt
  (`add_generation_prompt=True`) with sampling (`--gen-temperature`, `--gen-top-p`,
  `--gen-max-new-tokens`), one sequence at a time (`per-device-batch-size=1`). The KV cache is
  toggled on for `generate()` and off for the training forward (gradient checkpointing).
* **On-policy divergence** (`onpolicy_divergence`) on the student's generated tokens ONLY:
  `reverse_kl` (default, mode-seeking — the canonical on-policy distillation loss),
  `forward_kl` (mass-covering, for ablation), or generalized `jsd(beta)`. Reduced in fp32 on the
  selected tokens while the wide logit tensors stay bf16 — the same precision discipline as the
  stage-5 off-policy loss. No hard CE on an on-policy step (the student's tokens have no gold).
* **Off-policy branch** (`offpolicy_kd_loss`) is byte-for-byte stage-5 logit KD
  (`alpha*KL(teacher||student) + (1-alpha)*CE`) on the teacher-text completion, used only when a
  step draws off-policy under `λ<1`.
* **Validation** is the SAME hard-label CE on the completion span that stage 5 logs, so the
  on-policy val curve is directly comparable to the other arms (it does not depend on rollouts).
* **Eval + persist** reuse the shared path verbatim: attach the LoRA adapter to the stage-2b base
  endpoint, `kd_serve.score_endpoint`, `kd_eval.extract_verdict` (deterministic verdict),
  `kd_eval.judge_answers`/`quality_rollup` (shared reasoning-quality axes), then
  `persist_result(..., technique="onpolicy-kd")`. Scored against `judge_verdict` (root P-18).

## 4. S3 / results isolation
Writes under its own slice `knowledge-distillation/onpolicy-kd/` (data + output), consistent with
every other stage. Results go to the shared repo-root `../results/` as `onpolicy-kd__on-policy.json`.

## 5. Decision log

| ID | Decision | Rationale |
|---|---|---|
| S6-01 | On-policy KD is its own stage (6), framed as GKD with a `--lambda-onpolicy` knob | It is a distinct technique (student-sampled sequences), not a sub-arm of logit KD. The λ knob makes it a superset of stage-5 live (λ=0), so the comparison is clean and the extra arm is cheap. |
| S6-02 | Default divergence = `reverse_kl` (student‖teacher), on the student's tokens only | Reverse (mode-seeking) KL on on-policy samples is the canonical on-policy-distillation objective; it concentrates the student on verdict-decisive modes rather than covering the teacher's low-prob tail. `forward_kl`/`jsd` kept as ablation knobs. |
| S6-03 | No hard-label CE on an on-policy step | The student's sampled tokens have no gold completion to CE against; the teacher distribution is the only supervision. CE remains on the off-policy branch (which has the teacher text as target). |
| S6-04 | Teacher is live/co-resident only — no precompute | On-policy sequences are unknown until the student generates them, so the stage-5 offline shortcut is impossible by construction. This pins the instance to a teacher+student box (p4de-class for 32B; p5-class for 235B). |
| S6-05 | `per-device-batch-size=1`; rollouts generated one at a time | Correct and simple (no left-padding alignment of variable-length generations). Batched/vLLM rollout generation is the main throughput follow-up, deliberately deferred for a readable reference run. |
| S6-06 | Reuse stage-5 instance-preference lists; default teacher = 32B | 32B+1.7B co-resident is the cheaper box to prove the method on; 235B is a config change (teacher_hf_id + a bigger instance list), not a code change. |

## 6. Configuration reference

| Knob | Default | Where | Notes |
|---|---|---|---|
| `lambda-onpolicy` | 1.0 | `HP` (notebook) | fraction of steps on-policy; 1.0 pure on-policy, 0.0 == stage-5 live |
| `divergence` | reverse_kl | `HP` | reverse_kl / forward_kl / jsd |
| `jsd-beta` | 0.5 | `HP` | only when divergence=jsd |
| `gen-temperature` / `gen-top-p` | 1.0 / 0.95 | `HP` | rollout sampling |
| `gen-max-new-tokens` | 512 | `HP` | rollout length — the dominant throughput cost |
| `kd-alpha` / `temperature` | 0.5 / 1.0 | `HP` | off-policy branch weight / softmax temperature |
| `epochs` / `lr` / `grad-accum` | 2 / 1e-4 / 8 | `HP` | kept aligned with stage 5 for comparability |
| `TEACHER_PRESET` | `"32B"` | notebook config | ONE switch: `"32B"` (p4de) / `"235B"` (p5en) / `"gpt-oss-120B"` (p5en; for a GPT-OSS student — sizing unverified until the script supports GPT-OSS) / `"auto"` (stage-2 choice, on the matching preset's box, else p4de). Sets both teacher weights and the co-resident box; also tags the MLflow run `onpolicy-kd-<preset>`. NOTE: this stage does NOT follow the 2a teacher unless `"auto"` — the technique gate's error says so when the preset's family doesn't match the student. |
| `INSTANCE_PREFERENCES` | derived from preset | notebook config | must hold teacher + student co-resident; override by editing the preset's `instances` (add fallback types / reserved ARNs) |
| `TEACHER_MODEL_ID` | derived from preset | notebook config | HF repo id; `"auto"` reads `teacher_hf_id` from `teacher_config.json` |

## 7. Repository layout

```
On-Policy-KD.ipynb   stage-6 notebook (configure → upload → launch → watch → eval → health check)
src/train.py         on-policy trainer: rollout + onpolicy_divergence; off-policy branch == stage 5
src/requirements.txt HF stack + peft/hf_transfer/mlflow pinned for the training container
data/                train/val/test.jsonl PROJECTED from ../2-teacher-student-selection/data (gitignored)
SPEC.md              this file
../shared/           kd_common (ModelTrainer builder), kd_eval (judge/verdict), kd_serve (deploy/score)
../2-teacher-student-selection/data/  dataset split + teacher_config.json (shared upstream)
```

## 8. Open risks and gaps

| ID | Risk | Mitigation / next step |
|---|---|---|
| S6-R1 | Rollout generation in-loop (HF `generate`, bs=1) is slow — the throughput bottleneck | `student_rollout` runs under `eval()` and passes `use_cache=True` explicitly to `generate()` — essential, because `gradient_checkpointing_enable()` leaves `config.use_cache=False`, and without the KV cache each decoded token recomputes the whole context (O(L^2)): the first run clocked ~35s/rollout (~2.5-day ETA on p4de) from exactly this. With the cache it is normal autoregressive speed. Keep `gen-max-new-tokens` modest; further follow-up: vLLM rollouts / batched left-padded generation (S6-05). |
| S6-R2 | On-policy at a large teacher/student capacity gap can mode-collapse (seen on stage-5 live, S4-12) | Start from stage-5 live's collapse-fixed knobs (`temperature=1.0`, verdict-anchoring); watch the health-check verdict mix before trusting numbers; tune `--gen-temperature` and λ if it collapses. |
| S6-R3 | Reverse-KL on a thin top of the student distribution can be high-variance early | `--divergence jsd` (beta≈0.5) or a short off-policy warmup (`λ<1` for epoch 0) are available without code changes. |
| S6-R4 | 235B co-resident needs a p5-class box with capacity | Run 32B first; for 235B set `teacher_hf_id` + a p5en/p4de instance-preference list (reserved-capacity ARN if available). Code unchanged. |
