# Stage 7 — Consolidated comparison (SFT vs KD)

## 1. Objective
The ONE cross-technique view. Every technique (SFT-labels, SeqKD, logit-KD live, logit-KD offline)
plus the untuned **baseline** and the **teacher-ceiling** reference self-report a per-arm record to
the shared repo-root `results/`; this notebook loads them all and puts them on identical axes to
answer the headline question: **does distillation beat plain supervised fine-tuning, and which KD?**

It is its own stage — deliberately NOT a logit-KD notebook — because the comparison is
cross-technique, not logit-specific (it previously lived in `5-logit-kd/` as a logit-scoped
"A-vs-B" compare, which mislabeled it). Read-only: it runs no models and needs no endpoints.

## 2. Deliverables
* `Compare.ipynb` — loads `../results/*.json`, renders the consolidated scorecard + plots, offers
  teardown of the shared base endpoint (root P-17).

## 3. What it shows
* Verdict accuracy (+ Wilson CIs) by technique, **scored against the judge's ground-truth labels**
  (root P-18) — the same reference every arm uses, so techniques are comparable.
* Reasoning-quality scorecard (groundedness / completeness / calibration / reasoning_quality),
  computed through the shared `kd_eval.judge_answers` path (root P-14/P-15).
* Resource-vs-accuracy, per-arm confusion, and a facts-only best-per-technique summary.
* Reference lines: **baseline** (untuned student floor) and **teacher-ceiling** (the selected
  teacher) — so each technique is read against "no training" and "the teacher".

## 4. Contract
* Consumes only the shared `results/` (root P-15) — every stage writes its arm there via
  `kd_eval.persist_result(..., technique=…)`; Compare groups by `technique`.
* Declares no winner — surfaces the facts for the human (project convention).
* Final cell offers a single teardown-or-keep of the shared base endpoint (root P-17); tolerates
  arms that lack a quality block (e.g. non-representative offline k's).

## 5. Decision log
| ID | Decision | Rationale |
|---|---|---|
| S7-01 | Compare is its own stage (`7-compare/`), extracted from `5-logit-kd/` | The consolidated comparison is cross-technique (SFT/SeqKD/logit + references), not logit-specific; keeping it under logit-KD mislabeled it. Its `../results` / `../shared` / `../2-teacher-student-selection` paths are depth-relative, so the move needed no path edits. |
