# Stage 2 — Teacher selection: engineering spec

Scope of this document: the requirements, decisions and open risks behind
`2a-teacher.ipynb` (teacher selection) + `2b-student.ipynb` (student selection) and the stage-local method modules `teacher.py` / `student.py`. The pipeline-level
contract lives in the **root `SPEC.md`**; this file is the source of truth for how the
single shared teacher is chosen.

> **Pipeline context.** This is **stage 2** of the 6-stage pipeline. It consumes stage 1's
> `prompts.jsonl`, and emits the artifacts stages 3 and 4 both depend on:
> `candidates.jsonl`, `teacher_config.json`, and the completed `dataset.jsonl`.

Last updated 2026-09-19.

## 1. Objective

Choose exactly **one** teacher and record it, so both downstream techniques (SeqKD in
stage 3, logit KD in stage 4) distill from the same teacher. Selection is evidence-based:
each candidate teacher generates reasoning on the stage-1 prompts, a strict LLM judge
scores that reasoning on five axes, and the best non-collapsed teacher wins. The reasoning
a teacher produces *is* the audition — it is exactly the behavior the student must inherit.

Using one teacher for both techniques removes teacher-capacity as a confound: a later
SeqKD-vs-logit gap reflects the *method*, not the teacher.

### Non-goals

* No student training here. Stage 2 produces the training target (`dataset.jsonl`), not the
  student.
* Not a general model-quality benchmark — teachers are assessed only on the fit-reasoning
  task, by one judge.

## 2. Deliverables

| Deliverable | State | Location |
|---|---|---|
| Runnable teacher-selection notebook (load → audition → why-this-teacher → write) | complete | `2a-teacher.ipynb` |
| Runnable student-selection notebook (choose student → write student_config; shared base endpoint + baseline/teacher-ceiling benchmarks) | done | `2b-student.ipynb` |
| Stage-local method module | complete | `teacher.py` |
| Selection visual (`plot_teacher_ab`) | complete (rewritten 2026-09-15) | `../shared/seqkd_utils/report.py` |
| All candidate evidence | generated per run (gitignored) | `data/candidates.jsonl` |
| Chosen-teacher record | generated per run (gitignored) | `data/teacher_config.json` |
| Shared superset dataset | generated per run (gitignored) | `data/dataset.jsonl` |
| This spec | complete | `SPEC.md` |

## 3. KPIs

| KPI | Definition | Target |
|---|---|---|
| **Verdict correctness (PRIMARY, S2-09)** | teacher-vs-independent-judge verdict accuracy + commit precision on the stage-1 prompts | winner leads on accuracy; commit precision high enough to be a trustworthy target (decisive AND right) |
| Per-axis reasoning quality (tiebreaker) | judge mean per teacher on grounding / calibration / coverage / consistency / usefulness (1–5) | breaks near-ties in correctness; winner leads on the axes that matter |
| Paired significance | winner-vs-runner-up margin on prompts they decide differently, exact sign test | significant (p<0.05) on the axes the decision rests on |
| Verdict-collapse gate | max single-class share per teacher | any teacher >0.85 on one class is disqualified |
| Tokenizer compatibility | teacher shares the student vocabulary | required (hard gate for logit KD validity) |

## 4. Requirements

### 4.1 Candidates and judge (`teacher.py`)
* `CANDIDATE_TEACHERS` — the Bedrock model ids assessed in the A/B (currently Qwen3-32B and
  Qwen3-235B-A22B-2507). Both must share the *student* tokenizer for logit KD to be valid.
* `JUDGE_MODEL_ID` — `global.anthropic.claude-sonnet-5`, a **different family** from the
  teachers on purpose: a same-family judge would grade its own family's homework and wave
  through shared failure modes.
* `TEACHER_SYS` / `TEACHER_SYS_32B` / `teacher_sys_for` / `JUDGE_SYS` — the reasoning-generation
  and five-axis judging prompts. **Per-teacher rubrics (S2-10):** `teacher_sys_for(teacher_id)`
  routes each teacher to its own optimized verdict rubric. `TEACHER_SYS` (default, and the 235B
  rubric) carries the **gate_dcm_appl** rubric — an *applicability-first* clause (a constraint
  that cannot apply to the product's category, e.g. an electrical/noise/energy requirement on a
  passive part, is EXCLUDED, neither gap nor match) followed by an ordered decision-critical gate
  (contradiction → poor_fit; an unstated decision-critical must-have or two-way conflict →
  partial_fit; else good_fit). `TEACHER_SYS_32B` carries the **two_gap** rubric — the same
  applicability clause but a *commit-by-default* gate that hedges to partial_fit only when **two
  or more** decision-critical must-haves are unstated/conflicting, because the 32B teacher
  otherwise follows the single-gap rule too literally and collapses onto partial_fit (~65–69%).
  This supersedes the single shared **s1 dealbreaker** rubric of S2-08. `VERDICT_JUDGE_SYS` carries
  the same applicability clause so judge and teacher agree on inapplicable constraints. NOTE
  `JUDGE_SYS`'s `consistency` axis still describes the older free-form severity rule; it is
  deliberately left rubric-agnostic (it scores reasoning *quality*, not adherence to a specific
  gate), so the two are not in conflict.

### 4.2 Selection procedure
* Every candidate answers every stage-1 prompt; the five-axis `JUDGE_SYS` scores each answer's
  reasoning **quality**, and an independent `VERDICT_JUDGE_SYS` decides the **correct** verdict
  per prompt (once, teacher-independent — it never sees a teacher's answer).
* `assess_scores` aggregates the five axes to a per-axis mean + overall per teacher;
  `score_correctness` aggregates teacher-vs-independent-judge agreement (accuracy, decisiveness,
  commit precision, good/poor precision) per teacher.
* `choose_winner(assessment, vdist, correctness=...)` selects on **verdict correctness first**
  (best `accuracy`), breaking near-ties (<0.02) with the five-axis `overall` (S2-09); it still
  disqualifies any teacher that collapses onto one verdict class beyond `max_class_share` (0.85)
  — a collapsed teacher teaches the prior, not the reasoning. (Called without `correctness`, it
  falls back to the legacy reasoning-quality-only selection.)
* The work fans out across `AB_WORKERS` concurrent Bedrock workers; the judge token quota is
  the binding limit.

### 4.3 Bedrock → HuggingFace id mapping (S2-05)
* Stage 2 selects via Bedrock, so the winner is a **Bedrock** model id
  (`qwen.qwen3-32b-v1:0`). Stage 4 loads the teacher's **weights** locally via HuggingFace
  `from_pretrained`, which needs the **HuggingFace repo id** (`Qwen/Qwen3-32B`) — these are
  two namespaces for the same model. `teacher.py` holds `BEDROCK_TO_HF` and `hf_repo_for()`;
  the write step records **both** `teacher_id` (Bedrock) and `teacher_hf_id` (HF) in
  `teacher_config.json`. `hf_repo_for` raises loudly for an unmapped id rather than letting
  an opaque `HFValidationError` surface deep inside a training job.

### 4.4 Selection visual (`plot_teacher_ab`, S2-06)
* A headline banner (the conclusion + the deciding evidence) plus four panels:
  1. per-axis reasoning-quality **distributions** (stacked 1–5) per teacher — a mean hides
     shape, so the distribution shows *why* one teacher leads;
  2. **paired** same-prompt win-minus-loss margin per axis with exact sign-test p-values
     (controls for prompt difficulty; ★ marks significant margins);
  3. the verdict-collapse check against the 0.85 line, kept honest (a winner that skews
     toward one class is annotated, not hidden);
  4. a selection summary with a data-driven **Watch / caveats** block (verdict skew computed
     like-for-like against the runner-up's share of the *same* class; any non-significant
     axis; and the always-present single-judge caveat tied to R-01).

### 4.5 Artifacts written
* `candidates.jsonl` — every candidate's full answer to every prompt (retained as evidence;
  reproducible/inspectable).
* `teacher_config.json` — `{teacher_id, teacher_hf_id, judge_model_id, verdict_judge_model_id,
  tokenizer_compatible_with_student, rationale, used_by}`.
* `dataset.{train,val,test}.jsonl` — the **canonical 75 / 10 / 15 split (stratified by verdict)** of the superset,
  produced once here (seed=13) so every downstream stage consumes the identical split and no
  stage re-splits. val = training-time held-out loss curve; test = the accuracy eval slice.
* `dataset.jsonl` — the shared superset: each prompt + the **winner's** reasoning +
  `reference_verdict` (= winner's verdict) + meta.

## 5. Decision log

| ID | Decision | Rationale | Status |
|---|---|---|---|
| S2-01 | One teacher, chosen here, used by both techniques | Removes teacher-capacity as a confound in the stage-3-vs-4 comparison. | accepted (root P-03) |
| S2-02 | Judge is a different family from the teachers | A same-family judge shares blind spots with what it grades. | accepted |
| S2-03 | Disqualify verdict collapse (>0.85 one class) | A collapsed teacher teaches the class prior, not the reasoning; the student would inherit the shortcut. | accepted |
| S2-04 | Keep all candidate generations, train on the winner only | Full evidence retained for a reproducible decision; the training set carries one clean target. | accepted (root P-05) |
| S2-05 | Record both a Bedrock id and a HuggingFace id (`teacher_hf_id`) | Selection is on Bedrock; stage 4 loads weights via HF. Passing the Bedrock id to `from_pretrained` raised HFValidationError. Mapping is explicit in `teacher.py`. | accepted 2026-09-15 |
| S2-06 | Rewrote `plot_teacher_ab` to lead with distributions + paired significance + honest caveats | The prior visual showed only mean bars and buried significance; a selection record should show *why* and disclose the winner's drawbacks (e.g. verdict skew), matching the project's honesty conventions. | accepted 2026-09-15 |
| S2-07 | `TEACHER_SYS` emits the verdict wrapped in `<verdict>…</verdict>` as the FINAL line (reasoning-first) | The verdict was previously free-text (`good_fit`/…), which the eval had to recover positionally from prose — brittle, and it drove a long tail of unparseable eval outputs (the student naturalizes the label into "Good Fit", "Final Line:", inline sentences, markdown-italic, and truncates before reaching it). Wrapping it in an explicit delimiter, kept LAST so the answer still conditions on the reasoning, makes extraction unambiguous (`kd_eval.extract_verdict` prefers the tag) and turns truncation into a detectable incomplete generation. This is the single source-of-truth format change: the tag flows through `teacher_reasoning` into `dataset.jsonl`, becoming both SeqKD's SFT target and logit-KD's eval reference. The `<verdict>` tag is distinct from and outside the Qwen `<think>` scratchpad (stripped at generation by `bedrock.strip_thinking`, disabled at inference), so the two never collide. `kd_eval.split_verdict(text)` cleanly returns `(reasoning_without_tag, verdict)` so the reasoning trace is judged in isolation (no label leakage). Requires regenerating stage-2 targets and retraining all arms (root P-11 / stage-4 S4-R5). | accepted 2026-09-18 |
| S2-08 | `TEACHER_SYS` verdict logic is the **s1 "dealbreaker" numerical rubric**, and the quality-ranked recommendation is **Qwen3-235B-A22B** (reverses stage-3 D-01's 32B choice). *[Teacher ranking only — the ACTIVE teacher was later overridden to 32B; see S2-14.]* | The baseline free-form severity paragraph (S2-07 era) let the teacher **over-hedge to `partial_fit`** on any unstated attribute — a reflexive, unearned hedge that the student would inherit, and useless for a shopping assistant that must actually decide. A 2026-09-19 teacher-prompt sweep (s1–s7) measured each variant by **agreement with an independent verdict judge** (`VERDICT_JUDGE_SYS`, Claude Sonnet 5, a different family) on a fixed 250-prompt sample, on BOTH candidate teachers. **s1** — "break the need into components; +1 met / 0 unaddressed / −3 a stated attribute conflicts; any −3 → poor_fit, else total ≥ +1 → good_fit, else partial_fit" — won: it is simple (no fragile must-have/soft classification step, which s4/s5/s6 added and which the stronger model exploited to re-hedge) and it lifts decisiveness from baseline's ~44% to ~91–96% on both teachers. **Teacher choice used s1 as the single fixed control prompt** (the fair apples-to-apples variable — s1 is tuned to neither model, unlike s7 which was engineered for 32B's failure): at s1, **235B = 69% overall accuracy / 69% commit precision / 78% good-precision vs 32B = 63% / 63% / 62%** (N=250, one judge). 235B led at **every** fixed prompt (baseline/s1/s7), so the teacher ranking is robust to the prompt control even though the exact margin (3–13 pts) is not. Both share the Qwen3 tokenizer (vocab 151643), so 235B is fully valid for logit KD — the earlier "235B incompatible" belief was wrong; 235B's only cost is a bigger approach-A co-resident box (approach-B precompute sidesteps it). 32B is cheaper/faster to run but did not come close enough on target quality to justify picking the smaller model. NOTE the honesty caveat: commit precision is only ~63–69% even for the winner (s1 trades some precision for decisiveness), and this rests on one unvalidated judge (S2-R1/root R-01). **Adopting this requires regenerating stage-2 targets and retraining all arms** — see §9 (the same runbook as S2-07). | accepted 2026-09-19 |
| S2-09 | Selection optimizes **verdict CORRECTNESS as primary**, five-axis reasoning quality as the tiebreaker | The sweep (S2-08) exposed a gap: `choose_winner` selected on the five-axis `JUDGE_SYS` (reasoning QUALITY + internal consistency) only, but the teacher/prompt was actually *decided* on verdict CORRECTNESS against an independent arbiter. Those are different objectives — a teacher can produce well-grounded, internally-consistent reasoning that reaches the wrong verdict — so the notebook's selector could disagree with how we chose. Since verdict correctness is the operative definition of a good teacher for a shopping assistant (it must decide, and decide *right*), selection now scores both: `teacher.py` adds `VERDICT_JUDGE_SYS` (the independent judge decides the verdict for itself, never shown a teacher's answer) and `score_correctness` (per-teacher accuracy / decisiveness / commit precision / good- & poor-precision vs that reference); `choose_winner(assessment, vdist, correctness=...)` ranks by verdict `accuracy` first and breaks near-ties (<0.02) with the five-axis `overall`. The collapse gate (>0.85 one class) still applies. The notebook computes the independent reference ONCE per prompt (teacher-independent) and passes it in. Legacy call (no `correctness`) still falls back to reasoning-quality-only, so old callers work. Also aligned `JUDGE_SYS`'s `consistency` axis wording to describe the s1 rubric (it had still described the retired free-form severity rule) — cosmetic, since that axis scores reasoning quality, not s1 arithmetic. | accepted 2026-09-19 |
| S2-10 | **Per-teacher rubrics** (`teacher_sys_for`): 235B keeps **gate_dcm_appl**, 32B gets **two_gap**; both add an **applicability-first** clause, shared with `VERDICT_JUDGE_SYS`. Supersedes S2-08's single s1 rubric. | Two findings from a 2026-09-23 investigation drove this. (1) **The data/judge ambiguity was an inapplicable-constraint problem.** The balanced 33/33/33 source became 65% good_fit after 32B labeling; the two independent judges (Sonnet-5 vs GPT-5.6) agreed only 68.4% on a 250-prompt reference, and the disagreement concentrated on needs whose constraint does not apply to the product category (an electrical/noise/energy requirement on a passive door knob, water filter, shelf, bin, bulb — ~3–5% of the set, over-represented in disagreements). Adding an **applicability-first** clause (inapplicable ≠ unstated ≠ met: EXCLUDE it) to BOTH teacher and judge lifted judge agreement 68.4%→**74.4%** overall (66.7%→77.8% on passive parts) and improved both teachers' held-out accuracy — a net win, kept. (2) **One rubric cannot optimize both teachers.** A single shared gate (gate_dcm_appl) is right for 235B (held-out avg acc **0.69**, dist 26/47/27 across both small judges) but makes 32B follow the single-gap hedge too literally and collapse onto partial_fit (**~65–69% partial**, good_fit recall ~0.22; avg acc 0.54). A 32B-specific sweep (conf_gate / majority / **two_gap**) picked **two_gap** — commit by default, hedge only when **≥2** decision-critical must-haves are unstated/conflicting — lifting 32B to avg acc **0.64** with no class collapsed (dist ~30/50/20). With per-teacher rubrics the 235B–32B quality gap narrows from ~20 pts (shared rubric) to **~5 pts** (0.69 vs 0.64), which is the honest basis for weighing 235B quality against 32B cost — the human still decides. `teacher_sys_for(teacher_id)` maps 32B→`TEACHER_SYS_32B`, everything else (incl. 235B)→`TEACHER_SYS`; the A/B step generates each candidate under its OWN rubric (fair per-teacher comparison), and SeqKD's teacher-ceiling arm uses the chosen teacher's rubric. **Judge choice (verdict judge → GPT-6-sol).** The small judges are not "equal": they carry opposite symmetric biases (Sonnet-5 lenient→good_fit at 48/29/23; GPT-5.6 over-hedges→partial at 34/44/21) and agreed only 68.4%→74.4%. The n=9 hand-adjudicated anchor was too small to separate them (Sonnet 56% / GPT-5.6 33% / larger judges 67% — all within noise). Settled on the **full 250-prompt** cross-judge comparison instead: against the 3-judge majority consensus, **GPT-6-sol is the most central judge — 95.2% consensus agreement vs Sonnet 81.5% / GPT-5.6 93.5%** — and the best-balanced distribution (40/36/24, between the two small judges' opposite skews). Sonnet was the outlier (its good_fit leniency). So the **verdict-correctness arbiter was swapped to GPT-6-sol** (`VERDICT_JUDGE_MODEL_ID`, routed via `bedrock.judge_chat`); the five-axis reasoning-QUALITY judge stays on Sonnet (`JUDGE_MODEL_ID`). This is chosen on centrality + balance, NOT a measured human-correctness win (see caveats). Re-scored against the GPT-6-sol reference (held-out N=100): **235B (gate_dcm_appl) 0.72, 32B (two_gap) 0.62** — same ~10-pt ordering as under the small judges, so the teacher ranking is judge-robust. The teacher ranking also held under BOTH small judges (235B 0.64/0.74 vs 32B 0.40/0.57), confirming the swap does not change the teacher conclusion. HONESTY caveats: held-out N=100; accuracies rest on LLM judge references (only ~9–10 human-adjudicated cases, root R-01); 32B two_gap still leans partial (~50%). **Adopting this requires regenerating stage-2 targets and retraining all arms** (same runbook as S2-07/S2-08). | accepted 2026-09-23 |
| S2-11 | Teacher generation `max_tokens` 2000 → **4000** and a **conciseness** nudge added to both rubrics, to stop long analyses being truncated before the `<verdict>` tag | The rebuilt dataset had **76 / 4000 (~2%) `None` reference verdicts**. Validated they are NOT bad data or the teacher failing to judge: the `None` traces cluster at the token ceiling (mean **8591** chars, min 7050) vs labeled traces (mean **2720**, max 7911) — a clean separation. The teacher writes a normal ~2700-char analysis for most products but for a subset enumerates 60+ attributes item-by-item and runs out of the 2000-token budget **mid-sentence, before emitting `<verdict>`** — so the verdict is truncated off, not omitted. The pattern is **non-random** (it hits the longest-analysis products), so filtering the `None` rows would bias the dataset by class/category; fixed at the source instead. Two changes: (1) `teacher_generate` now passes `max_tokens=4000` (the longest truncated reasoning was ~2500 tokens, so 4000 leaves headroom for reasoning + verdict); (2) both `TEACHER_SYS` and `TEACHER_SYS_32B` gained a "BE CONCISE — reason ONLY over decision-relevant attributes, do not enumerate every spec, reach the verdict within budget" instruction, which both shortens padded enumerations and improves trace quality. Expected effect (to be confirmed on the next stage-2 regeneration): `None` rate → ~0. | accepted 2026-09-24 |
| S2-12 | Train/val/test split is **stratified by verdict** and re-ratioed to **75 / 10 / 15** (was a plain seeded 85/7.5/7.5 shuffle-and-slice) | A random slice can under-represent the minority **poor_fit** class in test purely by chance, destabilizing the per-class accuracy the eval reports on (poor_fit was already the weakest-measured class for both logit-KD arms). Two changes: (1) **stratify** — group rows by `reference_verdict`, shuffle each class with `seed=13`, take a per-class val/test fraction from EACH class (the `None`/unparsed stratum distributed too, not dumped into one split), reshuffle within each split so classes interleave; (2) **grow test to 15%** (val 10%, train 75%) — a larger *test* set is where per-class stability is bought, since val only feeds the val_loss/overfitting signal and does not need to be large. Verified on the current 4000-row set: every class present in all three splits, test balance ~58% partial / 29% good / 11% poor matching the source, splits disjoint, ratios 75.1/10.0/14.9, and **poor_fit in test ~64 (vs ~32 at 7.5%)** — roughly double, tightening its CI. Trade ~400 training rows (still ~3000, fine for LoRA) for that eval stability. Still done ONCE in stage 2 so stages 3/4 consume the identical split; seed keeps it reproducible. | accepted 2026-09-24 |
| S2-13 | Stage-2 write DROPS rows whose teacher trace has no parseable `<verdict>` (`reference_verdict is None`) before the write + split | Diagnosis of the None rows (S2-11 follow-up): after `max_tokens=4000` the None rate fell to ~0.7% (27/4000), and inspection showed **26/27 are runaway-length generations truncated mid-enumeration** before the verdict tag (15k–22k chars, teacher walking every attribute with numbered markdown headers) and **1/27 stated the verdict in prose but omitted the tag**. These are defective/uncaptured labels, not genuine hard cases — an unlabeled row is a null training TARGET, not realistic noise (the genuinely-ambiguous cases are already captured as `partial_fit`). So the write filters them out FIRST (before `dataset.jsonl`, `teacher_config` counts, and the stratified split), yielding a 100%-labeled superset; the count dropped is printed for audit. Verified on the 4000-row run: 4000 → 3973, zero None in any split, stratification/ratios preserved (75.1/10.0/15.0, poor_fit test 65). | accepted 2026-09-24 |
| S2-14 | **The chosen teacher is Qwen3-32B, by a documented human override** of the quality-ranked recommendation (Qwen3-235B-A22B). The pipeline runs the full distillation on **one** teacher at a time; a **two-teacher size study** compares a 235B-teacher pass against a 32B-teacher pass head-to-head. **Supersedes S2-08's "selected teacher = 235B".** | S2-08/S2-10 established that on the judge's verdict-correctness reference the 235B teacher ranks **~5–10 pts above** 32B (per-teacher rubrics: 235B 0.69–0.72 vs 32B 0.62–0.64) — that ranking is real and unchanged. But raw teacher accuracy is only *half* the question for distillation; what matters is how much of the teacher **transfers** to the small student. The 32B teacher is markedly cheaper to run (smaller co-resident box for logit-KD approach A; faster generation) and its outputs are hypothesized to distil **tighter** (smaller teacher↔student capacity gap). To settle this empirically rather than assume it, the operator **overrides the recommendation to 32B** and runs the pipeline end-to-end under BOTH teachers, then compares. `teacher_config.json` records the active choice (`teacher_id=qwen.qwen3-32b-v1:0`) with `rationale` naming it a human override of the 235B recommendation. **Finding (two-teacher size study):** the 32B teacher distils *tighter on every arm* despite its lower standalone accuracy — the gap-to-teacher shrinks 2–4× (e.g. SFT-labels 0.24→0.06, offline-k128 0.18→0.06) and the sequence-imitation arms gain large groundedness (SeqKD +2.42, offline-k128 +1.59), because the 32B teacher's more concise, grounded answers are easier and safer for the student to imitate. So the **smaller teacher is the better distillation teacher here**, which is the reason the override stands. The side-by-side evidence lives in the `Teacher-Size-Comparison` analysis (reads both runs' per-arm results). This resolves the apparent contradiction between the 235B quality ranking (S2-08/S2-10, correct) and the shipped 32B `teacher_config` (correct): the override is deliberate and evidence-backed. | accepted 2026-10-01 |

## 6. Configuration reference

| Knob | Where | Notes |
|---|---|---|
| `CANDIDATE_TEACHERS` | `teacher.py` | Bedrock ids; paired panel assumes exactly two |
| `BEDROCK_TO_HF` / `hf_repo_for` | `teacher.py` | Bedrock→HF id mapping for stage 4 |
| `JUDGE_MODEL_ID` | `teacher.py` | claude-sonnet-5 — five-axis `JUDGE_SYS` reasoning-QUALITY scoring |
| `VERDICT_JUDGE_MODEL_ID` | `teacher.py` | global.openai.gpt-6-sol — `VERDICT_JUDGE_SYS` verdict-CORRECTNESS arbiter (S2-10, most central on N=250); routed via `bedrock.judge_chat` |
| `JUDGE_SYS` / `JUDGE_AXES` | `teacher.py` | five-axis reasoning-QUALITY judge (tiebreaker) |
| `TEACHER_SYS` / `TEACHER_SYS_32B` / `teacher_sys_for` | `teacher.py` | per-teacher rubrics (S2-10): default/235B = gate_dcm_appl, 32B = two_gap; `teacher_sys_for(teacher_id)` routes |
| `VERDICT_JUDGE_SYS` | `teacher.py` | independent verdict-CORRECTNESS judge (S2-09, primary selection input) |
| `score_correctness` | `teacher.py` | per-teacher accuracy / decisiveness / commit precision vs `VERDICT_JUDGE_SYS` |
| `correctness=` arg | `choose_winner` | when passed, verdict accuracy is primary, five-axis overall breaks near-ties |
| `AB_WORKERS` | notebook | concurrent Bedrock workers (judge token quota is the limit) |
| `max_class_share` | `choose_winner` | 0.85 verdict-collapse gate |

## 7. Repository layout

```
2a-teacher.ipynb    stage-2a notebook (load prompts → audition → why-this-teacher → write teacher_config + dataset)
2b-student.ipynb    stage-2b notebook (choose student → write student_config; + shared base endpoint & baseline/teacher-ceiling benchmarks)
teacher.py          stage-local method (CANDIDATE_TEACHERS, BEDROCK_TO_HF, hf_repo_for,
                    TEACHER_SYS/TEACHER_SYS_32B/teacher_sys_for, JUDGE_SYS/VERDICT_JUDGE_SYS,
                    assess_scores, score_correctness, choose_winner)
data/               candidates.jsonl, teacher_config.json, dataset.jsonl (generated; gitignored)
SPEC.md             this file
../shared/seqkd_utils/report.py   plot_teacher_ab (the selection visual)
../shared/kd_eval.py              extract_verdict (re-exported by teacher.py)
```

## 8. Open risks and gaps

| ID | Risk | Mitigation / next step |
|---|---|---|
| S2-R1 | One judge model now (a) selects the teacher on verdict CORRECTNESS (S2-09), (b) breaks ties on reasoning quality, AND (c) grades stage-3/4 evals | The judge's role expanded with S2-09: it is now the correctness arbiter that *selects* the teacher, not only a quality scorer. Correlated errors between selection and eval are therefore more consequential, and "correct verdict" means "the judge's verdict" — an unvalidated definition. Surfaced in the selection visual's caveats and root R-01. **Validate the judge against human labels** (e.g. hand-label the s1-vs-alternative disagreement cases) before treating the correctness numbers as ground truth; the teacher *ranking* was robust across prompts, but the absolute accuracy figures inherit the judge's own rubric. |
| S2-R2 | Any existing `dataset.jsonl` predates the current `<verdict>`-tag prompt + the active teacher | Stale data may have been built on an older free-form verdict paragraph and/or a different teacher. Regenerate with the **active teacher recorded in `teacher_config.json`** (currently Qwen3-32B, per the S2-14 override) and the current `TEACHER_SYS`/`TEACHER_SYS_32B` rubrics via a full stage-2 run (`RUN_SELECTION=True`) before quoting stage-3/4 numbers as same-teacher (see §9). For the two-teacher size study, regenerate once per teacher and keep the runs' results archived separately. |
| S2-R3 | Winner's verdict mix can skew toward one class while staying under 0.85 | Eligible but flagged in the visual's caveats; means downstream verdict-accuracy reads near baseline, so the claim rests on the reasoning axes. |
| S2-R4 | A new candidate teacher without a `BEDROCK_TO_HF` entry | `hf_repo_for` raises loudly at selection time (not inside a training job); add the mapping when introducing a candidate. |

## 9. v2 `<verdict>` tag — retrain runbook (S2-07 / root P-13)

Adopting the `<verdict>…</verdict>` verdict format changes the DATA, so every arm must be
regenerated and retrained from stage 2 forward. Run in order:

1. **Regenerate stage-2 targets.** Run `2a-teacher.ipynb` end to end with `RUN_SELECTION=True`, then `2b-student.ipynb` to (re)choose the student.
   The updated `TEACHER_SYS` makes each candidate emit the trailing `<verdict>` tag; the winner's
   traces (with tags) are written to `dataset.jsonl` and the canonical `dataset.{train,val,test}.jsonl`
   split (seed=13). Sanity check: `grep -c '<verdict>' data/dataset.jsonl` ≈ row count, and
   `reference_verdict` is non-null for ~all rows (the tag makes `extract_verdict` deterministic).
2. **Re-project + retrain SeqKD (stage 4).** Re-run `4-sequence-kd` — it projects the new split and
   SFTs on the tag-terminated `teacher_reasoning`. The student learns to end with `<verdict>…</verdict>`.
   (The labels-only SFT baseline is now its own stage 3, `3-sft-labels`.)
3. **Re-precompute + retrain logit KD (stage 5).** Re-run `5-logit-kd`: the live job and the
   the offline precompute + k-sweep all consume the new split. (The offline approach MUST re-precompute — the
   teacher logits are tied to the exact target token sequence, which changed.)
4. **Re-evaluate.** The eval `VERDICT_FORMAT_HINT` already instructs the tag and `extract_verdict`
   prefers it, so the unparseable tail should collapse (the tag is unambiguous and truncation becomes
   detectable). Score all arms on the held-out `test` slice as usual.

Parsing: `extract_verdict` parses ONLY the `<verdict>` tag (the v1 free-text/marker fallback was
removed on purpose — the tag is the single format now, so there is nothing to stay compatible with).
It strips `<think>` first. Any old (v1, no-tag) trace is therefore unparseable and MUST be regenerated
before it is scored again — do not mix v1 and v2 data. Reasoning is scored in isolation via
`kd_eval.split_verdict` (both `<think>` and `<verdict>` removed).
