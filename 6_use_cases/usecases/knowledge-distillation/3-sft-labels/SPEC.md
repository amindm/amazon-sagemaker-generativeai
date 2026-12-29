# Stage 3 — SFT (labels-only) baseline

## 1. Objective
Fine-tune the chosen student on the shared prompts with a **labels-only** target — the assistant
turn is just the verdict line (`Verdict: good_fit`), with no teacher reasoning and no teacher
distribution. This is the **no-distillation baseline**: the control that every knowledge-
distillation technique (SeqKD, logit-KD live/offline) must beat to justify its added cost.

It is a standalone stage — deliberately *not* part of SeqKD. Labels-only SFT has nothing to do
with sequence-level KD; it is the baseline the KD techniques are measured against. Extracting it
(root P-16) keeps each stage a single technique and lets the consolidated stage-7 Compare present
a clean **SFT vs KD** study.

## 2. Deliverables
* `SFT-labels.ipynb` — the stage-3 method notebook (data projection → SFT training → own endpoint
  → shared-path eval → persist).
* One arm persisted to the shared `../results` root as `technique="sft-labels"`, arm
  `student (sft-labels)`, so stage-7 Compare consolidates it with the other techniques.

## 3. Method
* **Data (labels-only projection).** Consumes the canonical stage-2 split
  (`../2-teacher-student-selection/data/dataset.{train,val,test}.jsonl`) — no re-split. The train/val target is
  reduced to `Verdict: <v>` where `<v>` is the verdict parsed from the teacher trace; a row with no
  parseable verdict is dropped LOUDLY (never relabelled to the majority class). The test file keeps
  the full teacher target so the eval harness can read the reference verdict on the *same* shared
  held-out slice every technique is scored on.
* **Training.** `SFTTrainer` (LoRA) on the same student (`../2-teacher-student-selection/data/student_config.json`)
  and the same hyperparameters as SeqKD — the ONLY difference is the target (verdict line vs full
  reasoning), so the SFT-vs-KD comparison measures the target, not the trainer config. MLflow run
  name `sft-labels`; model package group `appliance-fit-sft-labels-v1`.
* **Eval.** Deploys its OWN DJL-LMI endpoint (base IC + the labels-only LoRA adapter), scores the
  shared test slice, and judges reasoning quality through the ONE shared path
  (`kd_eval.judge_answers` + the configured verdict judge, S2-10/P-14) so it lands on identical
  axes to the other techniques. Verdict is the deterministic `kd_eval.extract_verdict` tag parse.
* **Persist.** `kd_eval.persist_result("../results", "student (sft-labels)", metrics,
  extra={"quality": …}, technique="sft-labels")`.

## 4. S3 isolation
Writes under its own isolated slice `knowledge-distillation/sft-labels/` (data + finetuning-output),
consistent with the per-technique isolation used by every stage.

## 5. Decision log
| ID | Decision | Rationale |
|---|---|---|
| S3F-01 | Labels-only SFT is a standalone stage (extracted from SeqKD), reported as its own technique `sft-labels` | It is the no-distillation control, not a SeqKD sub-arm; making it independent keeps each stage one technique and lets the consolidated Compare present SFT vs KD on equal footing. See root P-16. |
| S3F-02 | Same student + same hyperparameters as the KD stages; only the TARGET differs (verdict line vs reasoning) | If anything but the target differed, the SFT-vs-KD comparison would measure hyperparameters instead of the value of the reasoning target. |
| S3F-03 | Own endpoint (base + labels adapter), not a shared one | Standalone stage → self-contained deploy/score/teardown; costs one extra endpoint deploy vs the old shared-endpoint arm, accepted for independence. |

## 6. Notes
Uses the shared `kd_eval` / `kd_serve` / `bedrock` helpers and the shared judge layer (P-14), so
the verdict judge is swappable by config and quality axes match every other technique.
