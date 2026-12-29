# Knowledge Distillation on Amazon SageMaker

Reference examples that distill a large **teacher** LLM into a small, deployable
**student** for a real task: **retail appliance fit-for-purpose reasoning** — given a
product record and a shopper's need, decide `good_fit` / `partial_fit` / `poor_fit` with
sound reasoning.

Two distillation techniques are demonstrated over the **same dataset and the same
teacher**, so their results are directly comparable:

- **Sequence-level KD (SeqKD)** — the student learns from the teacher's *generated
  reasoning text* (you only need the teacher's text outputs).
- **Logit-based KD** — the student learns from the teacher's *next-token
  distribution* (needs the teacher's logits — i.e. access to the teacher's weights), in
  two operational shapes: **A** co-resident
  live teacher and **B** precomputed top-k logits.

## Seven-stage pipeline

The repo is organized as a linear pipeline. Each stage is a folder with one or more
notebooks and produces artifacts the next stages consume.

| Stage | Folder | Produces | Consumed by |
|-------|--------|----------|-------------|
| **1. Data prep** | `1-data-prep/` | `prompts.jsonl` (problem instances: prompt + reference verdict) | 2, 3, 4, 5 |
| **2. Teacher selection** | `2-teacher-student-selection/` | `candidates.jsonl` (all candidate teachers' reasoning — selection evidence), `teacher_config.json` (the chosen teacher), and the completed `dataset.jsonl` (prompts + reference + **winner** reasoning) | 3, 4, 5 |
| **3. SFT (labels-only)** | `3-sft-labels/` | supervised-fine-tuned student on bare verdicts (the no-distillation baseline) + eval | — |
| **4. Sequence KD** | `4-sequence-kd/` | distilled student + eval | — |
| **5. Logit KD** | `5-logit-kd/` | distilled student(s) (live + offline k=8/k=128) + eval | 7 |
| **6. On-policy KD** | `6-on-policy-kd/` | distilled student from student rollouts scored by the live teacher (GKD) + eval | 7 |
| **7. Compare** | `7-compare/` | consolidated cross-technique comparison (SFT vs KD) — reads every arm from `results/`, no models run | — |

**One dataset, one teacher, shared across techniques.** Stage 1 defines the problem
instances; stage 2 chooses a single teacher (and generates the reasoning as part of that
selection). The resulting `dataset.jsonl` is a **superset** — each technique projects out
only the fields it needs:

- **SeqKD** uses `prompt_messages` + `teacher_reasoning` (its SFT target).
- **Logit KD** uses `prompt_messages` (+ `reference_verdict` for eval) and **ignores**
  `teacher_reasoning` — it distills from logits, not text.

Using one teacher for both techniques is deliberate: it removes any teacher-capacity
confound, so a SeqKD-vs-logit comparison reflects the *method*, not the teacher.

**Model families.** Teachers (stage 2a) and students (stage 2b) are selectable from Qwen3 and
GPT-OSS (e.g. `gpt-oss-120b` teacher → `gpt-oss-20b` student). Which techniques run depends on the
pair (root SPEC P-20); stage 2b shows this next to each student and stages 5/6 stop with the reason:

| Technique | Same family | Cross-family (Qwen ↔ GPT-OSS) |
|---|---|---|
| 3 SFT-labels, 4 SeqKD | ✅ | ✅ (text only) |
| 5 Logit KD, 6 On-policy KD | ✅ Qwen3 · ⏳ GPT-OSS (training scripts not yet adapted) | ❌ needs one shared tokenizer |

## Shared code

Cross-stage plumbing lives in **`shared/`** and is imported by each stage notebook via a
one-line path bootstrap in the first cell:

```python
import sys; sys.path.insert(0, "../shared")
%load_ext autoreload
%autoreload 2
```

| Module | Purpose |
|--------|---------|
| `shared/kd_common.py` | `ModelTrainer` builder, session/clients, `job_facts`, `resolve_output_dir` — no config constants |
| `shared/kd_eval.py` | verdict parser, accuracy/per-class metrics, persist/load results |
| `shared/kd_serve.py` | deploy / score / teardown student endpoints (DJL-LMI base IC + LoRA adapter IC) |
| `shared/seqkd_utils/` | generic plumbing (stats, plots, parsing, record helpers) |

Stage-specific modules live in their stage folder only when something unique would
otherwise clutter a notebook.

## Run order

Run the stages in order; artifacts flow forward:

1. `1-data-prep/` → builds `prompts.jsonl`.
2. `2-teacher-student-selection/` → tick which candidate teachers to audition (2a Step 1b) → they generate + are assessed → choose one → write
   `teacher_config.json` and the completed `dataset.jsonl`.
3. `3-sft-labels/` → SFT the student on bare verdicts (the no-distillation baseline) and evaluate.
4. `4-sequence-kd/` → SeqKD-distill and evaluate the student.
5. `5-logit-kd/` → logit-distill (live and offline, comparing k=8 vs k=128) and evaluate.
6. `6-on-policy-kd/` → on-policy-distill (GKD: student rollouts scored by the co-resident teacher) and evaluate.
7. `7-compare/` → consolidate EVERY technique's results into the cross-technique comparison (SFT vs KD).

Stages 3, 4, 5 and 6 are independent given stages 1–2, so they can be run in any order (each self-reports its arm to the shared `results/`; run `7-compare/` last). On-policy KD (6) is the one technique that needs the student's own rollouts, so like stage-5-live it requires the co-resident teacher box.

## Specs

- **`SPEC.md` (root)** — the **pipeline** contract: stage inputs/outputs, the shared
  dataset schema and per-technique projection, teacher-selection criteria, the
  single-teacher decision, and the cross-stage decision log.
- **Stage specs** — each stage keeps its own method-level `SPEC.md` for detail
  (thresholds, method decisions, results logs). All stages carry one:
  `1-data-prep/`, `2-teacher-student-selection/`, `3-sft-labels/`, `4-sequence-kd/`,
  `5-logit-kd/`, `6-on-policy-kd/`, and `7-compare/`. Look there for method-specific detail; look at the
  root SPEC for how the stages fit together.
