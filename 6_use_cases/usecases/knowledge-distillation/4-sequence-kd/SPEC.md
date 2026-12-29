# Stage 4 — Sequence-level KD: engineering spec

Scope of this document: the requirements, decisions, KPIs and open risks behind
`Sequence-KD Starter.ipynb`. The customer-facing framing of the use case lives in
`seqkd_appliances_use_case_spec.md` and is not repeated here; where the two overlap, that file is
the source of truth for tenets and this one is the source of truth for thresholds, configuration and
decision history.

> **Pipeline context (post-refactor).** This is now **stage 4** of the 5-stage
> `knowledge-distillation` pipeline. Data prep and teacher selection are shared upstream stages
> (`1-data-prep/`, `2-teacher-student-selection/`); the labels-only SFT baseline that used to live in this
> notebook is now its own **stage 3** (`3-sft-labels/`, root P-16), so this stage reports SeqKD's
> OWN performance (untuned base vs seq-KD vs teacher ceiling) — the SFT-vs-KD comparison lives in
> the consolidated stage-7 Compare. This notebook consumes the upstream artifacts
> (`../2-teacher-student-selection/data/dataset.jsonl` + `teacher_config.json`) and imports behavior from
> `../shared/`. The cross-stage contract and pipeline-level decisions are in the **root `SPEC.md`**;
> this file remains the source of truth for SeqKD *method* detail. Where a method-level decision
> here (e.g. D-01, the teacher choice) is superseded by a pipeline-level decision, the root SPEC's
> decision (P-03: one shared teacher) governs — see the note on D-01 below.
>
> Sibling stage specs now exist for every stage (`1-data-prep/SPEC.md`, `2-teacher-student-selection/SPEC.md`,
> `5-logit-kd/SPEC.md`). The generation-error-vs-unparseable separation this stage relies on
> in eval (D-31) is implemented in the shared `kd_serve.score_endpoint(..., return_errors=True)`
> and is reused by stage 4's per-arm eval diagnostic, so a broken endpoint is never read as a
> poorly-performing model.

Last updated 2026-09-15 (pipeline refactor; sibling SPECs + shared gen-error capture).

## 1. Objective

Produce the reference demonstration for an AWS blog post on sequence-level knowledge distillation.
The demonstration has to answer one question with measurement rather than assertion: does training a
small student on a large teacher's reasoning traces buy anything over training it on the same
prompts with only the final label?

The task is retail fit-for-purpose reasoning. Input is one appliance's spec record plus a shopper's
stated need. Output is a step-by-step chain that weighs each part of the need against a specific
attribute, then a verdict of `good_fit`, `partial_fit` or `poor_fit`.

Primary audience: ML practitioners and applied scientists who will read the post and reuse the
notebook on their own domain. The appliance shopper is the illustrative task and not a user.

### Non-goals

* Building a production shopping assistant. There is no retrieval, no catalogue, no multi-turn.
* On-policy distillation. Off-policy SFT on teacher sequences is stage one; on-policy is listed in
  section 10 of the notebook as an extension.
* Beating a state-of-the-art number on a public benchmark. The comparison is internal and paired.
* Any use of the review star rating as a verdict label. See decision D-08.

## 2. Deliverables

| Deliverable | State | Location |
|---|---|---|
| Runnable notebook, sections 0 to 10 | complete; sections 0–7 run at `N_TARGET=1200` (302 kept, 249/43 split); sections 8–9 (train + eval) not yet run | `Sequence-KD Starter.ipynb` |
| Support package for widgets, statistics and record shaping | complete | `seqkd_utils/` |
| Use case specification | complete | `seqkd_appliances_use_case_spec.md` |
| This spec | complete | `SPEC.md` |
| Blog draft | in progress | `SeqKD Blog — Refactored Draft.md` |
| Training and eval data | generated 2026-09-12: 302 kept, `train.jsonl` 249 / `eval.jsonl` 43 (labels-only built from train) | `data/train.jsonl`, `data/eval.jsonl`, `data/train_labels_only.jsonl` |
| Two customized students plus judge reports | not trained yet | model package groups, `judge_report.csv`, `judge_report_full.jsonl` |

## 3. KPIs

Reported in this order. The reasoning axes lead and verdict accuracy is second, for the reason given
in D-09.

| KPI | Definition | Target | Measured by |
|---|---|---|---|
| Groundedness, invented specifics | share of answers containing at least one factual claim the record does not support | seq-KD arm below the untuned base, and below 10% absolute | section 9 judge, `invented_claims` |
| Groundedness, unsupported inference | share of answers asserting category knowledge as fact about this product | seq-KD arm below the untuned base | section 9 judge, `unsupported_inferences` |
| Coverage | did the chain weigh every component of the need | seq-KD mean at or above 4.0 out of 5 | section 9 judge |
| Calibration | when the record was silent, was the gap named as a gap | seq-KD mean at or above 4.0 out of 5, and above the untuned base | section 9 judge |
| Verdict accuracy | match against the teacher reference verdict on the held-out slice | Wilson 95% lower bound above the majority-class baseline | section 9, `wilson()` |
| Reasoning lift over base | seq-KD minus untuned base on the four reasoning numbers | positive on coverage and calibration at minimum | section 9 delta table (SFT-vs-SeqKD comparison now lives in stage-7 Compare) |
| Format compliance | share of answers that parse | above 95% for both tuned arms | section 9, `unparseable` per arm |
| Capacity-wall check | mean trace length against reasoning score per arm | length must not grow while reasoning stays flat | section 9 panel 5 |
| Training set yield | share of generated traces surviving the five-axis gate | at or above 50% | section 5 keep rate |
| Pre-filter yield | share of generated needs clearing the difficulty floor | at or above 50% | section 5 pre-filter banner |

Two KPIs are deliberately absent. There is no latency or throughput target, because the
demonstration is about what the sequence teaches. And there is no absolute accuracy target, because
a skewed verdict distribution makes an absolute number uninterpretable; only the margin over the
majority-class baseline counts.

## 4. Requirements

### 4.1 Environment

* SageMaker Studio JupyterLab space, CPU kernel. Training runs on a separate GPU instance requested
  through the SDK.
* Execution role with `bedrock:InvokeModel`, S3 read and write on the working bucket, and SageMaker
  training and endpoint permissions.
* Bedrock model access enabled for three models: `qwen.qwen3-235b-a22b-2507-v1:0` (teacher),
  `qwen.qwen3-32b-v1:0` (needs, review extraction, losing A/B arm),
  `global.anthropic.claude-sonnet-5` (judge).
* The Bedrock client is built with `retries={"max_attempts": 8, "mode": "adaptive"}` and
  `max_pool_connections=64` because section 4b fans out to `AB_WORKERS` (default 32) concurrent
  workers, each holding a teacher call and a nested judge call open at once; the pool is sized ~2×
  workers. Observed quotas are generous (teacher `qwen3-235b` 10,000 requests/min; judge
  `claude-sonnet-5` 6,000,000 tokens/min), and the judge's token budget is the binding constraint,
  not the teacher's request rate — throughput is otherwise model latency, not throttling. If throttling
  does appear, lower `AB_WORKERS` (watch the judge first) rather than raising the retry count.
* Python 3.12, pandas 2.3, matplotlib 3.10, SageMaker Python SDK v3.

### 4.2 Grounding data

* Amazon Reviews 2023 (McAuley Lab), Appliances item metadata, raw JSONL from the Hugging Face CDN.
  Roughly 285 MB and 94k records.
* Records are normalized to a flat dict. Blank values are dropped rather than kept as empty keys, so
  that a missing attribute is genuinely missing from the prompt.
* Records with no structured `details` are discarded. The rest are ordered by a `richness` score that
  weights structured details double.
* `richness` counts detail keys, not whether their values are meaningful, so the richest-first pool is
  additionally screened by `looks_usable` (section 2): a record is dropped if its rendered block is
  more than 15% garbled tokens (hyphen/dot runs of single characters such as `RPG-D-D-D-Q-W-11`, or
  vowel-less alnum strings), or if it carries an impossible spec such as a sound level at or below
  2 dB. Without this, a corrupted placeholder record clears the richness floor on key count alone and
  then drives a false `calibration` failure because the teacher cannot cleanly name a gap in junk.
  See D-19.
* Product records are used as grounding inputs only. They are never labels.

### 4.3 Shopper needs

* Two sources in roughly equal measure. Synthetic needs cross one of seven named attribute
  `TENSIONS` with one of five `PERSONAS`. Review needs are reconstructed from a real review of the
  same product.
* Tension, persona and target class are rotated rather than sampled, so each gets its share by
  construction at any sample size.
* Every need is screened on its own before a teacher trace is bought. `screen_need` scores difficulty
  1 to 5; anything below `NEED_FLOOR = 3` is regenerated, up to `NEED_TRIES = 3` attempts. A product
  that never clears the floor is dropped without paying for a trace.
* Review needs are additionally checked for outcome leakage. A need that reveals what happened after
  the purchase is discarded.
* Needs are generated at `temperature=0.9`. Diversity is the goal there, so runs are not reproducible
  at the level of individual needs.
* Every attempt, accepted or rejected, is logged to `need_log` and reported in section 5.

### 4.4 Teacher generation

* One trace per product, generated greedily at `temperature=0.0`, because SeqKD should learn the
  teacher's mode and not a sample from it.
* `max_tokens=1200` per trace.
* `strip_thinking` removes any `<think>` block. A reasoning block must never reach a training target
  or the verdict regex.
* `TEACHER_SYS` requires the trace to enumerate, before reasoning, every attribute the need depends on
  that the record does not state, in an `unstated_attributes` array. Each listed gap is a promise the
  reasoning must not then fill with a typical value or category norm. This is a structural version of
  the earlier prose-only "name the gap" instruction, which both candidate teachers ignored ~30% of the
  time. See D-20.
* `TEACHER_SYS` then weights each constraint by importance — dealbreaker vs preference — from the
  need's wording and the product's purpose, recording it in `constraint_importance` with a `why` that
  must quote the need. At most two dealbreakers are allowed (D-27); if importance is unclear, pick the
  one or two the shopper most clearly cannot do without and treat the rest as preferences. The verdict
  then follows a **mechanical decision procedure** applied to that importance (D-30): a contradicted
  dealbreaker → poor_fit; an unstated/unconfirmable dealbreaker or an equal-weight conflict →
  partial_fit; every dealbreaker satisfied → good_fit (a missing SECONDARY preference never changes it).
  The `justification` must name which rule fired and the deciding constraint. This is what broke the
  ~90% partial_fit collapse (D-26) and, by making the verdict track its own reasoning, targets the
  `consistency` rejections that held keep rate at ~25% (D-30, R-12).
* **Anti-bluffing (D-32):** beyond forbidding invented figures, `TEACHER_SYS` forbids COMPARATIVE and
  NORMATIVE glosses on stated values — calling a value quiet/loud/powerful/efficient/typical-for-class,
  or treating a rating as evidence of durability/quality — because those, not fabricated numbers, were
  the dominant unsupported-claim leak (and the student inherits them). Only the bare stated value is
  grounded.
* Output is parsed as JSON with `unstated_attributes`, `constraint_importance`, `reasoning`, `verdict`
  and `justification`. An unparseable response is dropped, not repaired.
* The target verdict class is held across need retries so that retrying cannot rebalance the verdict
  mix.
* `N_TARGET` controls volume (default 1200). Generation is parallelised across `GEN_WORKERS` by
  assigning each product's source/band/verdict-target up front, then fanning out the stateless
  need → screen → teacher-trace work (D-29).

### 4.5 Filtering

* Every trace is scored by the judge on five axes: `grounding`, `calibration`, `coverage`,
  `consistency`, `difficulty`.
* Gate: 4 out of 5 on the first four axes, 3 on `difficulty` — but the `difficulty` floor is waived
  for decisive verdicts (good_fit/poor_fit), which are low-difficulty by construction; it applies only
  to partial_fit, where a low score signals a trivial lookup rather than a real tradeoff (D-27). The
  judge also scores 1 on `consistency` if a trace declares more than two dealbreakers.
* The judge also returns a calibration breakdown that explains *why* calibration scored what it did,
  and separates a capability failure from a prompt-format one: `gaps_correctly_listed` (gaps both
  declared in `unstated_attributes` and left unfilled), `gaps_missed` (real gaps the trace never
  listed and silently guessed — a capability signal, since a stronger model spots more), and
  `gaps_filled` (gaps the trace listed then filled anyway — a broken promise, a prompt-format signal a
  larger model does not fix). These are diagnostic only; they do not gate. Reported per model in
  section 4b and paired-tested there. See D-21.
* Scores are retained for rejected traces as well as survivors, because the rejection breakdown is
  the diagnostic.
* The judge is a different model family from the teacher. A same-family judge would share failure
  modes with the model it is filtering.

### 4.6 Split and decontamination

* One example per ASIN, then a near-duplicate pass on the rendered product block to catch listings
  that carry different ASINs but are the same product (a relist, a pack-size variant, a reseller
  copy). The block is reduced to its set of 5-word shingles and compared by the overlap coefficient
  (intersection over the smaller set), not Jaccard: a relist that adds boilerplate or drops a bullet
  changes the set sizes, and Jaccard reads that length difference as dissimilarity and lets the twin
  through. Two records whose overlap is at or above `SHINGLE_OVERLAP = 0.6` are treated as the same
  listing and only the first survives. Measured, near-identical listings score 0.6–0.95 while
  genuinely different products score 0.00. See D-18.
* Eval slice is 15% of what survives, and any eval example whose ASIN appears in training is dropped.
  ASIN-disjointness is then reinforced with the same overlap check across the boundary: an eval
  example whose block overlaps a training block past `SHINGLE_OVERLAP` is dropped, since a relist
  under a different ASIN would otherwise defeat the ASIN split.
* `VERDICT_CAP = 0.90` bounds the dominant verdict class as a share of what survives, dropping at
  random within the class.
* The cell prints the verdict mix before and after and the majority-class baseline that section 9
  quotes accuracy against.

### 4.6b Data split (upstream)
* Consumes the **canonical 75 / 10 / 15 split (stratified by verdict)** from stage 2 (`dataset.{train,val,test}.jsonl`, seed=13); this stage projects, it does not re-split (root P-12). The managed `SFTTrainer` gets **val** as its `validation_dataset` (so it logs a held-out validation loss to MLflow), and the section-9 eval harness scores **test** — a slice disjoint from the one the trainer watched. Replaces the earlier 85/15 split that reused one eval set for both.

### 4.7 Training

* `SFTTrainer` from SageMaker Python SDK v3, `compute` left unset so the job is serverless.
* `TrainingType.LORA`.
* Loss masked to response tokens.
* Runs tracked in MLflow.
* One seq-KD run (train on `train.jsonl`, the teacher-reasoning target) into its model package group.
  (The labels-only SFT baseline that used to be a second run here is now **stage 3**, `3-sft-labels/`
  — root P-16. The SFT-vs-SeqKD comparison lives in the consolidated stage-7 Compare.)

### 4.8 Eval

* Arms on identical held-out prompts: untuned base, seq-KD student,
  teacher.
* Serving path differs by arm type (D-31): the **base** arm is a JumpStart model → a plain
  MODEL_BASED endpoint, invoked with no component header. The **tuned** (LoRA) arms are customized
  models → SageMaker serves them as inference components (a base IC + an `-adapter` IC), and they MUST
  be invoked with `InferenceComponentName = "{endpoint}-adapter"` (you invoke the adapter). Getting
  this wrong is what produced a 100%-gen-error eval on the tuned arms in Run-1.
* Each arm has its own endpoint (own instance) with a per-run datetime-suffixed name so runs never
  collide. Deploys fire `wait=False` spaced `CREATE_STAGGER_S` apart (control-plane throttle
  mitigation); the arms then wait-for-InService and score concurrently, and scoring within each arm is
  itself parallelised at `EVAL_WORKERS` (D-33). Instance is `ml.g5.4xlarge` (moved off g5.2xlarge after
  InsufficientInstanceCapacity).
* The deploy loop is idempotent (D-34): re-running it skips InService arms and fully tears down a
  Failed arm (components adapter→base, endpoint, endpoint config) before redeploying, so a partial
  failure can be retried without disturbing healthy arms.
* Endpoints are **left running** after scoring (not auto-deleted) so results are inspectable; a
  dedicated cleanup cell and the deploy loop share `teardown_endpoint` — inference components first
  (adapters before their base, identified by `BaseInferenceComponentName`, via `wait_for_delete`),
  then the endpoint, then its endpoint config.
* The base arm gets the format instructions in a system prompt; the tuned arms do not, because they
  learned the format from their targets. This asymmetry is reported, not hidden.
* `unparseable` is counted and reported per arm, separately from wrong answers.
* Judge failures and generation errors are counted separately from model failures.
* Per-example judgements are written to `judge_report.csv` and `judge_report_full.jsonl`.

### 4.9 Reporting conventions

* Every rate carries a Wilson 95% interval.
* Every paired comparison uses the exact two-sided sign test, which is McNemar's exact test for
  keep/reject decisions. Ties are discarded, so the effective sample size is the number of discordant
  pairs and that number is reported next to the p-value.
* Verdict accuracy is always quoted against the majority-class baseline. An arm beats the baseline
  only when its Wilson lower bound clears it.
* Reports warn loudly when n is too small to separate arms.
* The section-4b "is the teacher the bottleneck" banner is driven by the rejection-rate spread, but
  defers to the paired `gaps_missed` capability signal on the calibration/grounding axes (D-24): a
  rate spread is noisy, the paired sign test is exact, so where they disagree the paired test wins.
* scipy is not a dependency. `math.comb` is exact and the tests are computed directly.

## 5. Decision log

| ID | Decision | Rationale and evidence | Status |
|---|---|---|---|
| D-01 | Teacher is **Qwen3-235B-A22B** (updated 2026-09-19; reverses the 2026-09-15 32B choice, which had itself reversed an earlier 235B choice) | History: the original Sept-2026 A/B favored 235B; a 2026-09-15 re-run after the prompt/verdict refactor (banning comparative/normative glosses + the severity-weighted verdict) reversed it to 32B (32B closed the gap and was cheaper + hardware-feasible as the co-resident live-approach teacher). The **2026-09-19 teacher-prompt sweep + fixed-prompt A/B (stage-2 S2-08)** reversed it back: standardizing BOTH candidates on the selected **s1 dealbreaker prompt** (the fair control, tuned to neither model), 235B is the stronger teacher on the independent verdict judge — 69% overall accuracy / 69% commit precision / 78% good-precision vs 32B's 63% / 63% / 62% (N=250), and 235B led at *every* fixed prompt tested (baseline/s1/s7), so the ranking is robust to the prompt control. 32B never came close enough on target quality to justify the smaller model despite its lower run cost. Both share the Qwen3 tokenizer (vocab 151643), so 235B is fully VALID for logit KD (the earlier "235B incompatible" belief was wrong); 235B's only cost is a larger live-approach co-resident box, which the offline precompute sidesteps. | accepted 2026-09-19: Qwen3-235B-A22B is the single shared teacher for both SeqKD and logit KD (root P-03). Requires regenerating stage-2 targets and retraining all arms (stage-2 SPEC §9). |
| D-02 | Student is Qwen3-1.7B, same family as the teacher | Identical tokenizer and chat format, so a bad result cannot be blamed on format mismatch. Puts capacity under test at 13x on active parameters and 138x on total. | accepted |
| D-03 | Judge is Claude Sonnet 5 | A different model family from the teacher, so the filter does not evaluate output produced by its own family and cannot wave through shared failure modes. | accepted |
| D-04 | Five-axis rubric, with `calibration` and `coverage` split out of `grounding` | Both candidate teachers substituted category knowledge for a missing spec in about 79% of traces, and a three-axis rubric charged that to `grounding`, where it was invisible. The split turned "the teacher is mediocre" into "the teacher prompt does not forbid bluffing". | accepted |
| D-05 | Needs come from two sources at roughly 50/50 | Synthetic tension needs produce `genuine_tradeoff` cases and train coverage; review needs produce `genuine_gap` cases and train calibration, the teacher's weakest axis. A set from one source teaches one skill. | accepted |
| D-06 | Seven named tensions, and independently checkable constraint pairs are forbidden | The most common easy-need failure was `constraints_independent`, two requirements the record answers separately. Naming tensions raised mean difficulty from 2.79 to 3.17 and took `genuine_tradeoff` from 2 of 18 to 5. | accepted |
| D-07 | Difficulty pre-filter in front of every teacher call, floor 3 | The prompt fix left about a third of needs too easy. A need is about 200 tokens against about 1200 plus judging for a trace, so rejecting at the need stage is where the budget is won. | accepted |
| D-08 | Star rating is used for stratification only, never as a verdict label | A rating measures whether the product satisfied that shopper, which depends on build quality, shipping, durability and the seller, none of which appear in the record. Rating-as-label would punish the correct answer "the record does not state this". Consequence: there is no ground-truth-response SFT baseline, and the labels-only control is the honest substitute. | accepted |
| D-09 | Reasoning axes lead the report, verdict accuracy is second and never alone | Hard fit-for-purpose cases are intrinsically mixed-verdict, so 90 to 93% of examples land on `partial_fit` regardless of how needs are built. A student that ignores the record can post about 90% accuracy. Steering the needs toward other classes only makes them easier: a case-type quota moved the verdict mix three points and blocked 43% of attempts. | accepted |
| D-10 | `VERDICT_CAP = 0.90` as a backstop, not a balancing mechanism | Balance can only be bought by discarding. A 0.70 cap on a 90/7/3 run throws away two thirds of the set for 20 points of baseline. Disclosure through the majority-class baseline protects the metric instead. | accepted |
| D-11 | Labels-only control is the primary baseline | Beating an untrained base model is nearly free. The blog's claim is about the sequence, so the comparator has to differ only in the target. | accepted; **SUPERSEDED by root P-16 (2026-09-24):** the labels-only SFT baseline is now its own stage 3 (`3-sft-labels/`) and the SFT-vs-KD comparison lives in the consolidated stage-7 Compare — SeqKD's own notebook now reports its performance vs the untuned base + teacher ceiling only. |
| D-12 | `AB_N = 100` paired examples, up from 24 | A sign test only sees discordant pairs. At 24 pairs, with about 60% discordance, power was 24% at q=.70 and 14% at q=.65, so the observed margins had roughly a one-in-four chance of detection. 80% power arrives near 86 pairs at q=.70. | accepted 2026-09-11 |
| D-13 | The A/B screens its needs and mirrors the 50/50 need mix | Otherwise the A/B judges teachers on questions the pipeline discards, and on half the distribution the student will actually be trained on. Before this, `difficulty` was the top rejection axis for both arms, which was a property of the questions and not of either teacher. | accepted 2026-09-11 |
| D-14 | The A/B runs in a thread pool (`AB_WORKERS`, now 32) | The loop carries no state between iterations, so it parallelises safely. Section 4's generation loop originally stayed sequential because it threads source/band/verdict counters across iterations — that has since been parallelised too, by assigning the balancing up front (D-29). Cost is linear in pairs; wall-clock is not. | accepted 2026-09-11, updated 2026-09-12 |
| D-15 | Presentation code moved into a local `seqkd_utils` package | Widgets, statistics and record shaping are not part of the method, and they were pushing the method off the screen. Prompts, model IDs, the rubric, the gate and the generation loop stay in the notebook. `%autoreload 2` keeps iteration fast. | accepted 2026-09-11 |
| D-16 | LoRA for the first run | Cheapest path to the comparison. Full fine-tuning is listed as a follow-up so the adapter rank can be ruled out as a confound for a capacity wall. | accepted, revisit |
| D-17 | Serverless `SFTTrainer`, no script and no container | The blog is about the method, and a custom training container would add surface area that has nothing to do with distillation. | accepted |
| D-18 | Near-duplicate decontamination uses the overlap coefficient on 5-word shingles at 0.6, not a Jaccard hash | The `shingle_hash` was defined but never wired in, so the "catch near-identical listings" claim was unmet. Wiring it revealed the naive form fails: at k=8 a one-word edit on a ~50-token block scores 0.40 Jaccard and slips through. Overlap coefficient at k=5 scores near-dupes 0.6–0.95 and distinct products 0.00. Applied both in-pool and across the train/eval split. | accepted 2026-09-12 |
| D-19 | Garbled/placeholder records are screened out of `POOL` after the richness floor | `richness` counts detail keys, so a corrupted record ("Grunt RPG-D-D-D-Q-W-11", "1 dB" sound level) clears the floor and then drives a false `calibration` failure that both teachers share — which masks the teacher-capability signal in section 4b. `looks_usable` drops blocks >15% garbled tokens or with impossible specs. | accepted 2026-09-12 |
| D-20 | Teacher must enumerate gaps in an `unstated_attributes` array before reasoning | The prose "name the gap" instruction was already present in `TEACHER_SYS` yet both candidate teachers bluffed ~30% of the time (calibration 26%/35% rejection). A required output field is a structural constraint that binds harder than prose. The array also flows into the SeqKD training target, so the student learns to enumerate gaps. | accepted 2026-09-12 |
| D-21 | Judge returns a calibration breakdown: gaps_correctly_listed / gaps_missed / gaps_filled | A single calibration score cannot say whether the teacher is the bottleneck. `gaps_missed` is a capability signal (a stronger model sees more gaps); `gaps_filled` is a prompt-format signal (a broken promise a larger model does not fix). Added as a measurement, paired-tested in 4b. Chosen over lowering the SHARED spread threshold, which would tune the diagnostic to produce the desired conclusion rather than measure it. | accepted 2026-09-12 |
| D-22 | Labels-only builder drops unparseable-verdict rows instead of defaulting to `partial_fit` | The control carries the central claim; a silent default to the majority class inflates the very baseline it is measured against. Skips are counted and warned. A miss now means the record shape changed, surfaced loudly, not hidden. | accepted 2026-09-12 |
| D-23 | `AB_N` lowered to 20 as a smoke-test size, with a `MIN_ATTRIB_N = 30` guard on the bottleneck banner | After the prompt and record fixes, section 4b is first run small to confirm the pipeline is clean (the new field parses, `gaps_filled` falls, no garbled records), not to decide the teacher. The exact sign test cannot false-positive at small n, only lose power, but the rejection-rate-based "is the teacher the bottleneck" banner can flip on noise, so it now degrades to "not enough data to attribute" below 30 scored traces per model. | done 2026-09-12: smoke passed, `AB_N` restored to 100; the `MIN_ATTRIB_N` guard stays in place |
| D-24 | The bottleneck banner defers to the paired `gaps_missed` capability signal before declaring a shared prompt failure | The rejection-rate spread is a difference of two noisy rates against a hard 0.15 cutoff, and it landed on the wrong side by a rounding point (21% vs 35% → 0.14) while the paired sub-metric showed 235B missing significantly fewer gaps (p≈0.005). | superseded 2026-09-12 by D-28: gaps_missed significance was marginal/flickering at n=100, so the override flipped the headline run to run; replaced with a banner that leads with the decisively-won reasoning axes and labels the marginal ones underpowered |
| D-25 | All chart drawing and table styling moved to `seqkd_utils.report` | The matplotlib/styler mechanics gave the reader no method insight and pushed the logic off the screen (cell 20 was 286 loc, cell 47 was 124). Extracted `plot_ab_panels`, `plot_prefilter`, `plot_filter_report`, `plot_eval_report` and the `style_*` helpers, all taking already-computed tables as arguments; the decision logic, banners and table construction stay in the notebook. Also moved the method-free text/parsing helpers (`shingle_hash`, `overlap`, `garbled_ratio`, `parse_json_block`). | accepted 2026-09-12 |
| D-26 | Teacher weights each constraint by importance (dealbreaker vs preference), from the need's wording and the product's purpose; equal weight when unclear | Diagnosed the ~90% partial_fit collapse: needs and the pre-filter kept the three target classes balanced (accept rates 58/63/73%), but the teacher then answered partial_fit to nearly everything (2/54/4 of 60) because any single unstated attribute dragged an otherwise-satisfied fit to partial. Weighting lets a satisfied dealbreaker plus only a missing SECONDARY preference be good_fit. Added `constraint_importance` output; the judge checks the ranking is justified-from-need. Calibration preserved. Extends D-06's symmetric-tension framing to asymmetric weighting. Result: partial_fit 90%→56%. | accepted 2026-09-12 |
| D-27 | Difficulty gate waived for decisive verdicts; dealbreakers capped at 2 | D-26 broke the collapse but overshot to poor_fit (36%) and starved good_fit (2 of 16 kept). Traces showed correct clean good_fits dying on `difficulty<3` (a clean fit is low-difficulty by construction; the floor exists to catch trivial LOOKUPS, a risk only on partial_fit) and the teacher over-declaring dealbreakers (6–9/need) so any unconfirmable one forced poor_fit and consistency sprawled. Fix A: difficulty gates partial_fit only. Fix B: ≤2 dealbreakers, judge penalises over-declaration. | accepted 2026-09-12, confirmed: at N_TARGET=1200 the kept mix is 61 good / 104 partial / 127 poor (all three classes healthy, majority baseline 43%); good_fit keep-rate recovered to ~30%. Tradeoff: overall keep rate fell to 25%, dominated by `consistency<4`, tracked as R-12 |
| D-28 | Bottleneck banner leads with decisively-won reasoning axes; `AB_N` raised to 200 | coverage/difficulty/consistency are won by 235B at p<0.001 every run, but gaps_missed/calibration flickered around p=0.05 (only ~20 discordant pairs at AB_N=100). 200 pairs ~doubles the discordant count (gaps_missed → p≈0.002), and the banner now states the choice rests on the stable axes and labels the marginal ones underpowered instead of flipping between "prompt" and "capability". A cross-run reporter was rejected because readers run the notebook once. Supersedes D-24. | accepted 2026-09-12 |
| D-29 | Section-4 generation parallelised by assign-then-fan-out (`GEN_WORKERS`) | The sequential loop was latency-bound (~4–8 serial Bedrock calls per example, one product at a time), which does not scale to the `N_TARGET`≈1200 needed for a trainable set. It stayed sequential because `make_example` threads three balancing counters (source, star band, verdict target). Fixed the same way section 4b does: assign every product's source/band/target up front on the main thread, then fan out the stateless per-example work (need → screen → teacher trace) across `GEN_WORKERS`; accept-side counters are updated on the main thread as results land, and pending futures are cancelled once `N_TARGET` is reached. The realised verdict/source mix must be checked on each run to confirm the pre-assignment preserved balance. | accepted 2026-09-12, confirmed: 1200 generated in 431s (~7 min) and 1200 judged in 120s (parallel filter, cell 23); by-target accept rates 52/60/64% and by-source 69/52% match the sequential runs, so balance was preserved. Judge-filter timing was linear (no throttling at 32 workers). |
| D-30 | Teacher verdict must follow a mechanical decision procedure from `constraint_importance`, and the justification must cite which rule fired | The keep rate was ~25%, and the dominant rejection was `consistency<4`: 810 of ~900 rejects, 486 of them rejected on consistency ALONE (grounding/calibration/coverage passing, mean 3.9/3.8/4.2, consistency 2.6). I.e. the teacher reasoned well but landed a verdict its own weighting did not imply. Fix: `TEACHER_SYS` now applies an ordered rule — dealbreaker contradicted → poor_fit; dealbreaker unstated/equal-conflict → partial_fit; all dealbreakers satisfied → good_fit (a missing secondary preference never changes it) — and the justification names the rule + deciding constraint. Judge consistency axis checks the verdict against the same procedure. Expected to roughly halve rejections (recover the ~486 consistency-only). | accepted 2026-09-12, pending re-test Run-2: removed `consistency` as the top reject (kept traces are verdict-consistent), but combined with D-32 it re-skewed the verdict mix back toward ~80% partial_fit (R-11 reopened). |
| D-31 | Eval deploy: base arm MODEL_BASED, tuned (LoRA) arms served as inference components and invoked via the `-adapter` component | Customized/training-job models are forced down `ModelBuilder._deploy_model_customization` (base IC + adapter IC) regardless of `inference_config` — they cannot be model-based. A JumpStart base model IS model-based. The first eval scored 0.0/100% gen-errors on both tuned arms because it invoked the IC endpoints without an `InferenceComponentName` header. Fix: `arm_component(arm)` returns None for the base arm and `f"{endpoint}-adapter"` for tuned arms; `endpoint_chat` passes it as `InferenceComponentName`. Deploy is staggered-parallel (wait=False, 1s create spacing) with thread-safe per-arm scoring. | accepted 2026-09-12 |
| D-32 | Anti-bluffing sharpened: forbid COMPARATIVE/NORMATIVE glosses on stated values, not just invented figures | Both the section-4b A/B and the Run-1 eval showed the teacher (and the student that inherits it) leaking unsupported claims -- not fabricated numbers but glosses like "44 dBA is library-quiet", "typically 8-10 inches", ratings treated as durability evidence. 235B did this MORE than 32B on the pairing (unsupported inferences p=0.003 favoring 32B), and it drove seq-KD's grounding regression in Run-1 (bluff rate 77%). `TEACHER_SYS` now bans naming a stated value quiet/loud/powerful/efficient/typical-for-class and bans rating-as-quality; the judge grounding axis scores 1 for a normative gloss, not only for an invented figure. | confirmed 2026-09-13 (Run-2): seq-KD grounding regression eliminated (−0.86 → +0.05), bluff rate 77% → 41%. Side effect: `grounding` became the top filter rejection, so keep rate did not rise (see R-12). |
| D-33 | Eval judging parallelised per arm; component-aware teardown | Eval was the last serial call-loop: score_into iterated the eval examples one-by-one (endpoint + judge call each), ~n×15s per arm. Now threaded at EVAL_WORKERS=12 per arm (arms already run concurrently). Cleanup cell deletes inference components before endpoints, adapters (identified by Specification.BaseInferenceComponentName, not by name) before their base, via InferenceComponent.delete()+wait_for_delete() -- a base cannot be deleted while its adapter exists. | accepted 2026-09-13 |
| D-34 | Section-9 deploy loop is idempotent; a shared `teardown_endpoint` clears a Failed arm fully before redeploy | So the cell can be re-run after a partial deployment failure without tearing down the healthy arms. Per arm: InService → skip; Creating/Updating → skip (waited on later); Failed/OutOfService → full teardown then redeploy; missing → deploy. `teardown_endpoint(name)` (shared with the cleanup cell) deletes inference components adapter(child)-before-base -- identified structurally by Specification.BaseInferenceComponentName -- then the endpoint, then its endpoint config (which the endpoint delete leaves behind). Relies on the per-run timestamped names staying fixed (do not re-run the ARMS cell between retries). | accepted 2026-09-13 |
| D-35 | Verdict is a severity-weighted JUDGEMENT (must-have vs nice-to-have), and partial_fit must be EARNED | Run-3 showed the verdict distribution collapsed to 83% partial_fit and, on the 26 non-partial eval cases, seq-KD hedged to partial on ~46% and did NOT beat the labels-only control on decisions -- good reasoning, weak judgement. Root cause: D-30's rule routed ANY unstated dealbreaker (and any tradeoff) to partial_fit. Rewrote TEACHER_SYS: good_fit iff all MUST-HAVES met (nice-to-haves never block or downgrade); poor_fit iff a must-have contradicted; partial_fit ONLY for a decision-critical unresolvable must-have, a genuine must-have conflict, or a true toss-up -- justification must name the must-have. NEED_SYS now makes shopper severity (must-have vs nice-to-have) explicit so there is a ranking to weigh. Judge consistency penalises BOTH a reflexive hedge (partial when must-haves are resolved / driven by a nice-to-have) and a reckless commit (good/poor past a genuinely unresolvable must-have). Supersedes D-30's mechanical rule. Aim: balanced good/partial/poor as a consequence of correct judgement, and a meaningful verdict-accuracy metric. Pending re-test. | accepted 2026-09-14 |
| D-36 | Primary evaluation is human review of the model's actual outputs, not the aggregate scorecard | Goal is a real-world usable model, not a statistical result. A human-review harness (last notebook cell) pulls a stratified sample (~45, balanced across the student's predicted verdicts) of real (need → product record → reasoning → verdict) triples into `human_review.csv` + an inline dump, with the judge's scores alongside and blanks for a human verdict / usable(y/n) / agree-with-judge(y/n). Reading these is how usability is judged AND how the LLM judge is validated (R-01) in one pass -- the judge grades every reported number and has never been checked against a human, so no aggregate is trustworthy until this is done. | accepted 2026-09-14 |

## 6. Configuration reference

| Knob | Default | Where | Notes |
|---|---|---|---|
| `TEACHER_MODEL_ID` | `qwen.qwen3-235b-a22b-2507-v1:0` | section 3 | hand-edited literal; section 4b reports a winner but does not write to it |
| `AUX_MODEL_ID` | `qwen.qwen3-32b-v1:0` | section 3 | needs and review extraction |
| `JUDGE_MODEL_ID` | `global.anthropic.claude-sonnet-5` | section 3 | screening, filtering, eval |
| `NEED_FLOOR` | 3 | section 4 | matches the rubric's `difficulty` gate |
| `NEED_TRIES` | 3 | section 4 | attempts before a product is dropped |
| `TARGET_MIX` | rotation over three verdict classes | section 4 | lands the requested class about half the time |
| `N_TARGET` | 1200 | section 4 scale-up cell | the expensive knob; kept traces ≈ `N_TARGET` × keep rate (~0.3), so ~1200 → ~380 kept, the floor for a meaningful section-9 split. Raised from 500 once generation was parallelised (D-29) |
| `GEN_WORKERS` | 32 | section 4 scale-up cell | concurrent generation workers; same binding limit as `AB_WORKERS` (judge tokens). See D-29 |
| `FILTER_WORKERS` | 32 | section 5 judge cell | concurrent judge calls for filtering; judge token quota (6M/min) is the limit |
| `EVAL_WORKERS` | 12 | section 9 deploy/eval cell | per-arm concurrency for scoring (endpoint + judge per example); bounded so a single-instance endpoint is not overwhelmed (D-33) |
| `CREATE_STAGGER_S` | 1.0 | section 9 deploy/eval cell | delay between endpoint creates to avoid control-plane CreateEndpoint throttling |
| `STUDENT_INSTANCE` | ml.g5.4xlarge | section 9 | eval endpoint instance; moved off g5.2xlarge after InsufficientInstanceCapacity. Endpoint names carry a per-run datetime suffix so runs never collide |
| `GEN_OVERDRAW` | 3 | section 4 scale-up cell | candidate-spec multiplier over `N_TARGET`, since ~2/3 of products never yield a kept trace |
| `AB_N` | 200 | section 4b | target in pairs, not products; raised from 100 so small-but-real effects (gaps_missed) clear p<0.05 on a single run (D-28) |
| `AB_REVIEW_SHARE` | 0.5 | section 4b | match the training mix |
| `AB_WORKERS` | 32 | section 4b | concurrent Bedrock workers; raised from 8 given large quota headroom (teacher 10k req/min, judge 6M tok/min). Lower it only if the judge token quota — the binding one — starts throttling |
| `max_pool_connections` | 64 | section 3 | boto pool, sized ~2× `AB_WORKERS` (teacher + nested judge call per worker); keep in step with `AB_WORKERS` |
| MAX_DEALBREAKERS | 2 (prompt rule) | section 4 `TEACHER_SYS` | at most two constraints may be dealbreakers; the judge penalises over-declaration (D-27) |
| `AB_OVERDRAW` | 3 | section 4b | candidate pool multiplier for screening |
| `MIN_ATTRIB_N` | 30 | section 4b | below this many scored traces per model, the bottleneck banner refuses to attribute a cause; see D-23 |
| `CANDIDATES` | 32B, 235B | section 4b | paired tests assume exactly two |
| `GATE` | 4, except `difficulty` at 3 | section 4b rubric cell | the filter in section 5 |
| `VERDICT_CAP` | 0.90 | section 6 | backstop on the dominant class |
| `SHINGLE_OVERLAP` | 0.6 | section 6 | overlap-coefficient threshold for near-duplicate listings, k=5 shingles; see D-18 |
| eval split | 0.15 | section 6 | ASIN-disjoint, reinforced by the overlap check |
| `TrainingType` | LORA | section 8 | see D-16 |

## 7. Repository layout

```
Sequence-KD Starter.ipynb   stage-3 method notebook (SFT training + eval + human review)
                                       — consumes ../2-teacher-student-selection/data/dataset.jsonl + teacher_config.json;
                                       data prep and teacher selection are now stages 1-2, not here
data/                                  train/eval.jsonl PROJECTED from the shared dataset (section: preamble)
seqkd_appliances_use_case_spec.md      use case specification, tenets
SPEC.md                                this file
SeqKD Blog — Refactored Draft.md       blog draft

../shared/seqkd_utils/                 support package (moved to shared/, imported via ../shared bootstrap)
  stats.py       wilson, sign_test
  report.py      banners, chips, rate_bar, plot_score_dist; the section-4b/5/9 figures and table stylers
  records.py     normalize, richness; shingle_hash, overlap, garbled_ratio
  parsing.py     parse_json_block
../shared/kd_common.py, kd_eval.py, kd_serve.py   shared behavior (ModelTrainer builder, eval, serving)
../2-teacher-student-selection/data/  dataset.jsonl (shared superset), teacher_config.json (chosen teacher)
```

The `seqkd_utils` boundary (D-15): the package holds only presentation, statistics, record/text
shaping and generic parsing — nothing that decides what a model sees or how it is judged. It now
lives in `../shared/seqkd_utils/` and is imported via the first-cell `sys.path.insert(0, "../shared")`
bootstrap. The decision logic, prompts, model IDs, rubric and gate stay in the notebook. Note the
notebook must run standalone: it does not read SPEC.md or the use-case spec at runtime.

## 8. Constraints and assumptions

* Bedrock quotas are not the binding constraint at current settings — the teacher allows 10,000
  requests/min and the judge 6,000,000 tokens/min, and `AB_WORKERS = 32` uses a small fraction of
  both. The judge's *token* budget binds before the teacher's request rate, so it is the one to watch
  when scaling `AB_WORKERS` up. Wall-clock is otherwise dominated by model latency, not throttling.
* Cost scales with `N_TARGET` and `AB_N`. Section 4b at 100 pairs (the decision size) is roughly 200
  teacher calls, 200 judge calls and 150 to 250 need and screening calls; the `AB_N = 20` smoke run
  (D-23) is about a fifth of that. Section 4 at `N_TARGET = 1200` (parallelised, D-29) is the bulk of
  the spend; cost is linear in kept traces but wall-clock is not, since generation now fans out across
  `GEN_WORKERS`.
* Needs are sampled at `temperature=0.9`, so keep rates carry noise between runs. Only orderings and
  paired comparisons should be quoted, not exact rates.
* The teacher's verdict is the reference, not ground truth. On identical pairs, two competent
  teachers agreed only 67% of the time, so roughly a third of verdict accuracy measures agreement
  with this particular teacher's judgement calls.
* One judge model selects the teacher, screens the needs, filters the training set and grades the
  eval. Correlated errors across those four roles are not ruled out.

## 9. Open risks and gaps

| ID | Risk | Impact | Mitigation or next step |
|---|---|---|---|
| R-01 | Judge-against-human agreement has never been validated | Every reported number (reasoning scorecard, verdict accuracy) is graded by the Claude judge; under the usability goal (D-36) this is the primary risk, not a footnote | Mechanism now in place (D-36): the human-review harness surfaces the judge's scores next to the model's actual outputs for a stratified sample, so filling in `human_review.csv` yields judge-vs-human agreement. BLOCKING for any usability claim. Not yet done. |
| R-02 | Capacity wall at 13x active parameters | The student may learn the register and not the reasoning, which looks like a win on verdict accuracy | Section 9 panel 5 plots trace length against reasoning score. Follow up with a student size sweep. |
| R-03 | No ground-truth-response SFT baseline exists | The labels-only control is a weaker comparator than distillation guidance normally asks for | Stated openly in the use case spec and the blog. Consequence of D-08. |
| R-04 | Verdict distribution is intrinsically skewed to `partial_fit` | Absolute accuracy is uninterpretable | Majority-class baseline plus Wilson lower bound, and reasoning axes lead the report. |
| R-05 | D-01 originally rested on a directional ordering, not a significant result | A reader could reasonably ask for the significant version | Largely resolved: the 100-pair paired run gives significant edges for 235B on coverage and difficulty (p<0.001) and gaps_missed (p≈0.005). Residual caveat is run-to-run noise on keep rate / gate decision — quote the reasoning-axis wins, not the aggregate. |
| R-06 | `TEACHER_MODEL_ID` does not follow the A/B winner automatically | A re-run that flips the winner will be silently ignored | Called out in the section 4 markdown. Wiring it up is a small change and still open. |
| R-07 | Tension by persona coverage is thin at a few hundred examples | Some cells of the grid may have one example or none | Rotation guarantees the marginals. Report the grid; widen `TENSIONS` and `PERSONAS` when scaling. |
| R-08 | Eval set is generated before training, from the same generator | Weaker than a post-freeze eval batch | Section 6 does ASIN-disjoint splitting plus an overlap-coefficient near-duplicate check within the pool and across the train/eval boundary (D-18). A freshly generated post-freeze batch is the stronger check and is listed in section 10. |
| R-10 | The originally-stored section-4b outputs predated the prompt/record fixes (D-19, D-20, D-21) | The old "bottleneck is the teacher prompt" banner and 26%/35% calibration rates reflected the old prompt on dirty data | Resolved 2026-09-12: section 4b re-run at 100 after the fixes. `gaps_filled` fell to ~0.10 for both models (prompt fix landed); the residual calibration gap is `gaps_missed` (capability, p≈0.005 for 235B), and D-24 makes the banner say so. Stored numbers are now post-fix. |
| R-11 | Teacher collapsed onto `partial_fit` (~90%); the training set had almost no good_fit/poor_fit signal | Section-9 verdict accuracy would be pure majority-class baseline, and the student could not learn the minority verdicts | RESOLVED 2026-09-12 by D-26 (importance weighting) + D-27 (difficulty waiver + dealbreaker cap). Confirmed at N_TARGET=1200: kept 302 → 61 good / 104 partial / 127 poor, majority baseline 43%, train/eval split 249/43. All three verdict classes were well represented after D-26/D-27. REOPENED 2026-09-13 (Run-2): D-30's mechanical rule (unstated dealbreaker → partial_fit) plus tighter anti-bluffing re-skewed the kept mix to ~80% partial_fit (249/45/16). Verdict accuracy is uninterpretable again; reasoning axes still carry the claim, so this does not block the result — but the verdict-diversity work partly reversed. |
| R-12 | Filter keep rate ~25% at N_TARGET=1200, dominated by `consistency<4` | Generation spends ~4× the calls it keeps | Root cause confirmed from filter_log: of ~900 rejects, 810 fail consistency and 486 fail consistency ALONE (grounding/calibration/coverage passing) — the teacher reasoned well but the verdict did not follow its own weighting. Fix applied (D-30). Run-2 result: keep rate stayed ~27% (not ~50%). D-30 did remove consistency as the top reject, but D-32's stricter grounding gate became the new binding reject, so net keep rate was unchanged. Getting to n≥100 eval now means raising N_TARGET, not relying on keep-rate gains. |
| R-13 | `teardown_endpoint` (pure AWS resource plumbing) currently lives in the notebook (cell 40), not in `seqkd_utils` | Minor D-15 boundary inconsistency -- it decides nothing about the method, so it belongs in a module | Deferred by choice to avoid module/import churn during an in-flight run (Run-2). Post-Run-2: move to `seqkd_utils/serving.py` with signature `teardown_endpoint(endpoint_name, sagemaker_client, *, delete_config=True)` (session injected), export from `__init__`, rewire cells 40/44/50, update D-15 + repo layout. |
| R-09 | Sections 8–9 (train + eval) not yet run end to end | The two training jobs and the four-arm eval are untested against real artefacts | Partly resolved: sections 0–7 now run and `data/` is generated (302 kept). Remaining: run both training jobs on `train.jsonl` and `train_labels_only.jsonl`, then the section-9 eval. |

## 9b. Results log

Recorded so the next run can be compared against it. Numbers are per-arm on the section-9 eval.

### Run 1 — 2026-09-12 (baseline)

* **Config:** N_TARGET=1200 → 302 kept (25% keep) → 249 train / **43 eval**. Teacher Qwen3-235B, student
  Qwen3-1.7B LoRA. Eval n=43 (below the n≥100 the report wants; all deltas "directional, not
  publishable"). This run used the *pre*-D-30 teacher (no mechanical verdict procedure) and required a
  re-score against the live endpoints with the `-adapter` component (D-31) after the first attempt
  gen-errored on the tuned arms.

* **Reasoning scorecard (tenet means, 1–5):**

  | arm | grounding | completeness | calibration | reasoning_q | tenet_mean | halluc.% | bluff% | verdict_acc |
  |---|---|---|---|---|---|---|---|---|
  | base (untuned) | 2.77 | 2.49 | 2.23 | 2.19 | 2.50 | 74% | 81% | 0.30 |
  | **seq-KD** | 3.35 | 3.49 | 3.49 | 3.05 | 3.44 | 60% | 77% | 0.535 |
  | labels-only | 4.21 | 2.84 | 2.63 | 2.84 | 3.22 | 5% | 40% | 0.535 |
  | teacher | 4.00 | 3.77 | 4.07 | 3.79 | 3.95 | 51% | 60% | 0.744 |
  | majority baseline (always "poor_fit") | — | — | — | — | — | — | — | 0.44 |

* **What the sequence bought (seq-KD − labels-only):** completeness **+0.65**, calibration **+0.86**
  (the two reasoning tenets the claim rests on — landing), but grounding **−0.86** and mean tenet only
  **+0.22**. Verdict accuracy identical (both 0.535, +9.3% over baseline, not significant at n=43).

* **Reading:** seq-KD reasons more completely and calibrates better than the bare-label control, but
  **inherits the teacher's bluffing** (bluff 77% vs labels-only 40%), which is why grounding regressed —
  the labels-only model scores high on grounding largely by abstaining (it barely reasons). This is the
  R-02 capacity-wall / "learns the teacher's register" tension, showing as a real, honest tradeoff.

* **Caveats:** n=43 too small to publish; grounding regression may shift with more data; judge is
  unvalidated (R-01).

### Run 2 — 2026-09-13

* **Config:** N_TARGET=1200 → 325 kept (**27% keep**) → 264 train / **46 eval**. Same teacher/student.
  This run added D-30 (mechanical verdict procedure), D-32 (anti-bluffing), D-31/D-33 (fixed parallel
  deploy + adapter invoke). Eval ran clean — no gen-errors on the tuned arms (adapter invoke fixed).

* **Reasoning scorecard (tenet means, 1–5):**

  | arm | grounding | completeness | calibration | reasoning_q | tenet_mean | halluc.% | bluff% | verdict_acc |
  |---|---|---|---|---|---|---|---|---|
  | base (untuned) | 2.91 | 2.39 | 2.35 | 2.02 | 2.55 | 63% | 72% | 0.46 |
  | **seq-KD** | 4.14 | 3.89 | 4.50 | 3.82 | 4.17 | 23% | 41% | 0.913 |
  | labels-only | 4.09 | 2.76 | 2.59 | 2.80 | 3.14 | 4% | 37% | 0.913 |
  | teacher | 4.30 | 3.80 | 4.70 | 3.98 | 4.27 | 26% | 30% | 0.957 |
  | majority baseline (always "partial_fit") | — | — | — | — | — | — | — | 0.85 |

* **What the sequence bought (seq-KD − labels-only) — the claim, and it LANDS:** grounding +0.05,
  completeness **+1.13**, calibration **+1.91**, mean **+1.03**, **no axis regressed**. seq-KD reaches
  ~98% of the teacher's reasoning quality (tenet_mean 4.17 vs 4.27). Versus Run-1 (mean +0.22, grounding
  −0.86) this is a clean, decisive win.

* **What worked:** D-32 anti-bluffing killed the grounding regression — seq-KD bluff rate 77% (Run-1) →
  41%, hallucination 60% → 23%; grounding delta −0.86 → +0.05. D-30 removed `consistency` as the top
  reject (kept traces are verdict-consistent → clean eval).

* **What did NOT improve as predicted:**
  1. **Keep rate stayed ~27%** (Run-1 25%). D-32 raised the `grounding` bar (now the dominant reject),
     offsetting D-30's consistency recovery — a quality/quantity trade, not a volume gain. So eval N is
     still 46, below the n≥100 needed to publish the deltas without the sample-size caveat.
  2. **Verdict distribution re-collapsed to ~80% partial_fit** (249/45/16 kept). D-30's "unstated
     dealbreaker → partial_fit" rule plus tighter anti-bluffing push more cases to partial_fit, partly
     reversing D-26/D-27's diversity. Verdict accuracy is therefore pure-baseline noise again (both
     students 0.913 vs 0.85 baseline, not significant) — correctly buried by the report.

* **Bottom line:** the reasoning claim is strong and clean; verdict accuracy remains uninterpretable by
  design; still need a larger eval (n≥100) to publish, and the keep-rate/verdict-collapse trade is the
  open tuning question. Next lever for N is raising `N_TARGET` (keep rate won't climb without relaxing
  a gate we do not want to relax).



### Run 3 — 2026-09-13 (N_TARGET=5000, overnight)

* **Config:** 5000 target → 6048 needs → 1066 kept (**29% keep**) → **867 train / 152 eval**. Same
  teacher/student, all session fixes in place. Ran clean end-to-end (no gen-errors; deploy+eval worked).
  Eval **n=152 clears the n≥100 publishability bar** — the reasoning deltas no longer carry the
  sample-size caveat.

* **What the sequence bought (seq-KD − labels-only) across runs:**

  | axis | Run-1 (n=43) | Run-2 (n=46) | **Run-3 (n=152)** |
  |---|---|---|---|
  | grounding | −0.86 | +0.05 | **+0.28** |
  | completeness | +0.65 | +1.13 | **+1.23** |
  | calibration | +0.86 | +1.91 | **+2.36** |
  | tenet mean | +0.22 | +1.03 | **+1.29** |

* **Scorecard (Run-3 tenet means):** base 2.68 / seq-KD **4.27** / labels-only 2.99 / teacher 4.13.
  seq-KD bluff rate 24% vs labels-only 45% (anti-bluffing held). **seq-KD matches/edges the teacher on
  every reasoning axis** (gap-to-ceiling row all positive, mean +0.14) — defensibly stated as "the 1.7B
  student reaches the 235B teacher's reasoning quality" (the edge is partly the judge rewarding the
  student's cleaner format, so do not over-claim "beats the teacher").

* **Caveats (unchanged, documented):** keep rate stuck ~29% (grounding-bound; volume came from raising
  N_TARGET, not keep-rate); verdict distribution collapsed to 83% partial_fit again (R-11), so verdict
  accuracy is uninterpretable noise — both students ~0.87 at an 83% baseline, seq-KD −2.6% vs
  labels-only which is mode-collapse noise, correctly buried by the report. The claim rests on the
  reasoning axes, which are decisive.

* **Bottom line:** the central claim is proven at publishable n — distilling the reasoning sequence
  beats the bare-label control on completeness/calibration/grounding with no regression, and the
  student reaches teacher-level reasoning. Remaining blocker to publish is R-01 (judge-vs-human
  validation), not the result itself.

## 10. Definition of done

Before the blog post can be published:

1. Sections 0 through 9 run end to end on one machine, from an empty `data/`.
2. Both training runs complete and both students are scored on the same eval slice.
3. Verdict accuracy for the seq-KD arm has a Wilson lower bound above the majority-class baseline,
   or the post says plainly that it does not.
4. Coverage and calibration for the seq-KD arm exceed the labels-only arm, with the discordant-pair
   count and p-value quoted for each.
5. Judge-against-human agreement measured on at least 50 hand-labelled eval answers (R-01).
6. The capacity-wall plot is read and interpreted in the post, whichever way it comes out.
7. Every number in the post traces to a cell in the notebook that a reader can re-run.
