# Fine-tuning a small decision model to route LLM traffic — and knowing when not to trust it

*By Giuseppe Zappia (gzappia), Amin Dashti (dashtiam), and Kanwaljit Khurmi (kkhurmi)*

Most classification and routing in an LLM stack is done by prompting a chat model and parsing the
prose it writes back. That works until it doesn't: the model is slow, it costs per token, and the
"confidence" you get is a number it made up. A *decision model* is the alternative. It doesn't
generate text — it reads a state and typed questions and returns an answer with a **calibrated**
probability, in one forward pass, in about 100 ms on a cheap GPU.

This post is a hands-on, reproducible walkthrough: it fine-tunes an open 2-billion-parameter
decision model on a realistic task — routing requests at an LLM inference gateway — and measures,
step by step, whether it actually helped. It uses only open models and public datasets, so you can
run every step yourself and get comparable numbers; it is a worked example of a technique, not a
deployed product. The base
model is [Strands Decider](https://github.com/strands-labs/strands-decider), specifically the
checkpoint `StrandsAgents/strands-decider-E2B-gemma4-v1-2610` (an E2B Gemma-4 torso with a decision
head), released under **Apache-2.0**. The short version: on the routing decision it matters for,
accuracy went from **0.94 to 0.999** on synthetic data and from **0.74 to 0.83** on a balanced mix
of real traffic, and its confidence got meaningfully more honest in both. On two of the four
questions, fine-tuning roughly doubled accuracy but the confidence stayed untrustworthy — and that
asymmetry is the most useful thing we learned.

**Where this fits (and what it is not).** This is not a general fine-tuning tutorial, and it is not a
replacement for managed routing. [Amazon Bedrock Intelligent Prompt
Routing](https://aws.amazon.com/bedrock/intelligent-prompt-routing/) already routes between models
in a family as a managed service, and AWS publishes general SageMaker fine-tuning guidance. We use a
custom decision model for two things those don't give you: a **custom multi-class routing taxonomy**
(here five workload classes plus three secondary questions, not just a quality/cost tier within one
model family) and a **calibrated confidence you can threshold on**, so the gateway can auto-route
above a confidence bar and escalate below it. The post's focus is that routing taxonomy, the
calibration, and knowing which decisions are safe to automate — not the mechanics of fine-tuning in
general.

Everything here uses open models and public datasets and is fully reproducible: [gitlab.aws.dev/dashtiam/decision-model-training](https://gitlab.aws.dev/dashtiam/decision-model-training).

![architecture](assets/architecture.png)

*End to end: a frontier model generates requests and a stronger one labels and verifies them on
Amazon Bedrock; a single-GPU Amazon SageMaker training job runs prepare → fine-tune → calibrate →
evaluate; the fine-tuned model serves routing decisions behind the gateway, which acts on thresholded
confidence. Datasets and model artifacts move between stages through Amazon S3, and logged decisions
feed periodic recalibration on real traffic.*

## What a decision model is

A decision model answers three kinds of typed question about an input:

- **choice** — pick one of N named options, with a probability for each.
- **noul** — a yes/no question, returned as P(true).
- **score** — a level on an ordered scale, returned as an expected value.

Every answer carries a confidence, and — this is the point — that confidence is *calibrated*: on
data it's seen, an answer at 0.9 confidence is right about 90% of the time. That lets you write a
real policy: act automatically above a threshold, escalate to a human or a bigger model below it.
A chat model's self-reported confidence gives you none of that.

**What "calibrated" means, and why it's separate from accuracy.** Two questions look alike but
aren't. *Accuracy* asks whether the top answer is right. *Calibration* asks whether the probability
on that answer is honest — if the model stamps 0.7 on a batch of requests, about 70% of them should
actually be correct. The two come apart all the time: a model can be accurate but over-confident
(says 0.99, right only 90% of the time), so you can't trust its 0.99 to mean "safe to auto-act." We
put a number on calibration with **ECE** (Expected Calibration Error): bucket predictions by stated
confidence, measure how far each bucket's confidence sits from its real accuracy, and average — 0 is
perfect. And we picture it with a **reliability diagram**, which plots stated confidence (x) against
observed accuracy (y); a perfectly calibrated model lies on the diagonal, a point above the diagonal
is under-confident, below it is over-confident. Accuracy and ECE are the two numbers to watch
throughout this post: fine-tuning has to improve routing *and* keep the confidence honest.

The catch is that a released decision model is calibrated for *its* training distribution, not
yours. Point it at your taxonomy and it's out of distribution — the answers may still be decent,
but the probabilities drift. Fine-tuning fixes both the accuracy and the calibration on your data.

## The task: routing at an inference gateway

A request hits a gateway. Before it can be dispatched to the right engine and hardware, something
has to decide what kind of request it is. We framed that as four typed questions:

| question | type | options |
|---|---|---|
| `workload` *(headline)* | choice | `chat`, `rag`, `summarize`, `agent`, `code` |
| `tier` | choice | `small`, `mid`, `large`, `frontier` |
| `complexity` | score | 0 trivial · 1 moderate · 2 hard · 3 expert |
| `long_context` | noul | would it need a > ~8K context window? |

`code` is the interesting class — a code-generation request a naive keyword router dumps into
`chat`. The hard part is the boundary: "explain what recursion is" is `chat`; "write a function
that reverses a linked list" is `code`. A router that only pattern-matches on the word "function"
gets this wrong constantly.

The model reads the request as a small structured state — the prompt plus three metadata fields
(`attached_tools`, `declared_max_tokens`, and a token *count* for any attached context, not the
text itself, so states stay small).

## Step 1: generate the data (with a frontier model, carefully)

We have no labeled production traffic, so we generated a dataset with Amazon Bedrock. This is a
standalone tool — fully decoupled from training — and the design choices are what make the result
trustworthy rather than circular:

- **A frontier model generates** diverse, realistic requests across 15 domains and 7 writing styles
  (terse, rambling, frustrated, typo-ridden, non-native), with ~30% deliberately borderline cases.
- **A stronger model labels the gold holdout** (the dev and calibration sets) and **verifies the
  training labels**: it re-labels every training row, and rows where the two models disagree on
  the headline `workload` are dropped. Kept rows carry the stronger model's labels.
- **No leakage.** The training pool and the holdout pool are generated separately and
  de-duplicated, so held-out examples are genuinely unseen scenarios — not reworded training rows.
  (An earlier version that decorated the same templates leaked, and every model scored a
  meaningless 1.0. Fixing that was the single most important methodological step.)

The final run: ~3,500 training rows, 1,500 held out, balanced across the five workload classes,
with a generator/verifier headline agreement of **0.985**.

Using a frontier model to label data for a 2B model is exactly the point — it's distillation. The
question the whole project answers is: *can a 2B model learn to route the way a frontier model
does, at 100 ms and no per-token cost?*

## Step 2: fine-tune (one GPU, under an hour)

We started from the released checkpoint and used Strands' `init_from` route: it warm-starts the
released LoRA adapter and the small "pointer head" that reads the answer off the model's hidden
states, and trains both on our rows. Two details matter:

- A **frozen-KL anchor** to the released model keeps the fine-tuned answers close to the original,
  so it specializes on our taxonomy without forgetting general skill.
- It runs on **a single GPU**. A 2B decision model fine-tune on a few thousand rows is
  compute-light — peak memory under 20 GB, well under an hour. We ran it as an Amazon SageMaker
  training job (prepare → train → calibrate → evaluate) on `ml.g6e.2xlarge` (one L40S) for the
  headline runs and `ml.g7.2xlarge` for the later augmentation runs; see the cost table below.

Calibration is a required step, not an afterthought: an `init_from` run resets the model's
temperature, so we refit it on a held-out slice before evaluating. Skip it and the confidence
thresholds — the entire reason to use a decision model — don't hold.

## Step 3: evaluate honestly

The baseline is the released model served zero-shot but **recalibrated on the same calibration
slice** the fine-tune used. That's deliberate: the released model's carried temperature was fit on
public data, so refitting it on our data is the fair "best you can do without fine-tuning" number.
Anything less would flatter the fine-tune.

We score on 750 gold, disjoint, deliberately-ambiguous development examples:

- **accuracy** — did it route correctly?
- **Brier / ECE** — how well do the probabilities match reality? (lower is better)
- **coverage at 5% error** — the business number: what fraction of traffic can you automate while
  keeping the error rate among automated decisions under 5%?

## The result

On the headline `workload` routing decision:

| metric | released (recalibrated) | fine-tuned |
|---|---:|---:|
| accuracy | 0.943 | **0.999** |
| Brier ↓ | 0.094 | **0.003** |
| ECE ↓ | 0.064 | **0.022** |
| confident errors (≥0.9, wrong) ↓ | 2 | **0** |
| coverage @ 5% error | 0.979 | **1.00** |

That's ~43 routing errors out of 750 down to 1, Brier cut ~28×, calibration error cut ~3×, and
full auto-routing within a 5% error budget. The result reproduced exactly across two independent
runs.

![metrics comparison](assets/synthetic_comparison.png)

The reliability diagram tells the calibration story, with a twist. The released model is actually
*under*-confident — it's right more often than it claims — with one badly miscalibrated bin, which
is what inflates its ECE. Fine-tuning makes the confidence sharp and concentrated where the model
is correct. (The fine-tuned curve is sparse because almost all its mass sits at high confidence;
don't over-read the single low point, it's a tiny-count bin.)

![reliability diagram](assets/synthetic_reliability.png)

## Where fine-tuning helped — and where it didn't

Here's the part that's easy to leave out and shouldn't be. The dataset has four questions, and the
per-question picture is not uniform:

| question | type | released acc | fine-tuned acc | fine-tuned ECE ↓ | safe to automate? |
|---|---|---:|---:|---:|---|
| `workload` | choice (5) | 0.943 | **0.999** | 0.022 | **yes** — 100% coverage at 5% error |
| `long_context` | noul | 0.835 | **1.000** | 0.000 | yes — but it's ~deterministic from the token count |
| `tier` | choice (4) | 0.419 | 0.733 | 0.065 | **no** — 33 confident-but-wrong; 0% coverage at 5% error |
| `complexity` | score (0–3) | 0.364 | 0.707 | 0.049 | **no** — big relative gain, still ~0% coverage |

A 2B decision model, fine-tuned on a few thousand rows, **nails a bounded, well-defined routing
decision** (`workload`) with trustworthy confidence, and **trivially learns a threshold rule**
(`long_context` is just "is the token count over ~8K"). It does **not** reliably learn
**subjective, multi-way or ordinal judgments** (`tier`, `complexity`). Accuracy roughly doubles on
those, but the confidence isn't good enough to act on — and `tier` actually gets *confidently
wrong* more often after tuning.

That asymmetry is the practical lesson. If you're routing to a known set of handlers, a small
fine-tuned decision model is an excellent, cheap, calibrated choice. If you're asking it to make a
fuzzy severity or quality call, keep a human or a bigger model in the loop, or redefine the
question until it's crisp.

## Does it hold on real traffic?

Synthetic numbers are easy to overfit, and an earlier real draw from chat logs alone was almost all
`chat` and `code` — so this time we built a **balanced 5-class real mix**: 100 real prompts per
workload class, 500 total, one real source per class — `chat` from
[WildChat](https://huggingface.co/datasets/allenai/WildChat-1M), `code` from
[CodeAlpaca](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k), `rag` from
[MS MARCO](https://huggingface.co/datasets/microsoft/ms_marco), `summarize` from
[GovReport](https://huggingface.co/datasets/ccdv/govreport-summarization), and `agent` from
[xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k). A strong model labels
every prompt and we bucket by the gold label, so **every class has genuine real support**. Both
models are recalibrated on a held-out slice of 250 real calibration rows (50 per class), with the
isotonic layer fit on the same slice.

**Two ways to recalibrate — temperature vs. isotonic.** Recalibration adjusts a model's confidence
numbers to match its real accuracy, without retraining the model or changing which answer it picks.
**Temperature scaling** is the simple version: divide the raw scores by one learned number before
the softmax. It's cheap and preserves the ranking, but it's a single global knob — it can only
sharpen or soften every confidence by the same factor, so it can't fix a model that's under-confident
in one range and about right in another. **Isotonic calibration** (isotonic regression) is the
flexible version: it learns an arbitrary non-decreasing mapping from stated confidence to observed
accuracy, fit on the held-out calibration set, so it can bend the curve wherever the model is off.
That flexibility is why it drives real-traffic ECE far below what temperature alone reaches. The two
trade-offs: isotonic needs a few hundred labeled calibration examples to fit a smooth mapping, and —
because it only remaps confidence — it never changes the argmax, so **accuracy is identical with or
without it** (only Brier and ECE move).

| metric (real 5-class mix, n=500; isotonic fit on 250 real cal rows) | released | released + isotonic | fine-tuned | fine-tuned + isotonic |
|---|---:|---:|---:|---:|
| accuracy | 0.742 | 0.742 | **0.830** | **0.830** |
| Brier ↓ | 0.353 | 0.144 | 0.232 | **0.093** |
| ECE ↓ | 0.113 | 0.053 | 0.076 | **0.033** |
| coverage @ 5% error | 0.540 | 0.532 | **0.724** | 0.706 |
| confident errors ↓ | 0 | 6 | 3 | **0** |

(Balanced 5-way, so chance is 0.20. `+ isotonic` = a post-hoc isotonic calibrator fit on the 250
real calibration rows; it remaps confidence only, so accuracy and the confusion matrix are identical
to the uncalibrated column. This balanced mix is a harder, more honest test than the earlier
chat-heavy draw, which is why absolute accuracy is lower — but the fine-tune-vs-base gap is now a
clean, per-class measurement.)

![real-traffic metrics](assets/real_comparison.png)

![real-traffic reliability](assets/real_reliability.png)

*On the real 5-class mix (n=500, isotonic fit on 250 real calibration rows). Top: the `+ isotonic`
bars roughly halve Brier and ECE and drop confident errors to zero, while accuracy and coverage are
unchanged. Bottom: the temperature-only curves are mis-calibrated; the isotonic variants pull onto
the diagonal.*

![real workload confusion — released](assets/real_confusion_workload_released.png)

![real workload confusion — fine-tuned](assets/real_confusion_workload_finetuned.png)

*Per-class `workload` confusion on the real mix (rows = gold, columns = predicted). Top: the
recalibrated **base** collapses `rag` entirely — all 100 MS MARCO queries are called `chat` (0%
recall). Bottom: the **fine-tuned** model recovers 33 of them at 100% precision, and lifts `chat`
recall to 0.95 and `code` to 0.88. `summarize` is 100/100 for both — it keys off the
`context_docs_tokens` metadata, not the document text — and `agent` is 99/100. Every class now has
real support, so these off-diagonal cells are a real measurement, not an artifact of chat-only logs.*

Three findings:

- **The accuracy win holds on a balanced mix.** Fine-tuning lifts `workload` accuracy from 0.742 to
  0.830 (+8.8 points, far above the 0.20 chance line). The win is a clean per-class measurement now,
  not a chat-heavy average.
- **`rag` is the hard boundary, and it's where fine-tuning helps most.** The recalibrated base calls
  *every* `rag` prompt `chat` — 0% recall. Fine-tuning recovers a third of them (33% recall) at 100%
  precision. The reason is honest: a real MS MARCO query ("what is the capital of…") reads exactly
  like a chat question; the "rag-ness" lives in whether retrieved docs are attached, which the base
  ignores and the fine-tune partly learns. The remaining confusion (67 `rag`→`chat`, 10 `code`→`chat`)
  is why `chat` precision is only 0.55 and why ~30% of traffic can't clear the auto-route bar.
- **A cheap isotonic layer fixes calibration without touching accuracy.** On this mix the fine-tuned
  model's ECE drops 0.076 → **0.033** and Brier 0.232 → **0.093** after an isotonic layer fit on 250
  real calibration rows, and its confident errors fall to **zero**. Accuracy and the confusion matrix
  are unchanged (isotonic only remaps confidence).

The per-question asymmetry from the synthetic eval reproduces on real traffic: `long_context` is
perfect (1.000), `workload` is strong (0.830), but `tier` (0.790 accuracy yet **45** confident errors,
2.8% coverage at a 5% error budget) and `complexity` (0.774, 5.2% coverage) remain unsafe to automate
— exactly the "crisp vs subjective" split called out above.

The real-traffic verdict on a balanced mix: fine-tuning raises routing accuracy from 0.74 to 0.83,
concentrates the remaining mistakes in one genuinely ambiguous boundary (`rag` vs `chat`), and — with
an isotonic layer on 250 real calibration rows — is better calibrated (ECE ~0.03) while making zero
confident errors. The honest caveat is coverage: only ~70% of real traffic clears a 5% error budget
for full auto-routing, so the rest (mostly the `rag`/`chat` overlap) should fall back to a heavier
check. On real traffic, not just synthetic, the decision model ends up both more accurate and better
calibrated than the base.

## Can we fix the weak class? A real-data augmentation experiment

The real-traffic result left one obvious loose end: `rag`. The synthetic-only model routed most
retrieval queries to `chat`. Digging into the errors showed why — a real MS MARCO query ("what is
the currency for croatia") reads exactly like a chat question, and the only signal that it is `rag`
is the `context_docs_tokens` metadata, which the synthetic-only model weighted weakly. The prompts
the model got right and the ones it got wrong were statistically indistinguishable in text; the
boundary lives in the metadata.

That diagnosis makes a testable prediction: show the model real examples of that exact shape during
training and it should learn the boundary. So we ran a controlled A/B. From one real mix we cut
three disjoint slices — train, dev, calibration — and trained two models that differ **only** in the
training data: a **baseline** on 3,500 synthetic rows, and an **augmented** model on the same 3,500
plus 1,000 real rows (200 per class). Both were evaluated on the identical 500-row real dev set. An
assembly step hard-fails if any training row shares an input with the eval set, so the comparison
can't be contaminated.

| metric (real mix, n=500) | baseline (synthetic only) | augmented (+ real) |
|---|---:|---:|
| workload accuracy | 0.804 | **0.980** |
| ECE ↓ | 0.081 | **0.015** |
| coverage @ 5% error | 0.694 | **1.000** |
| **rag recall** | **0.15** | **0.99** |
| chat precision | 0.51 | **0.97** |

Adding 1,000 real rows took `rag` recall from 0.15 to **0.99**. This was not a trade: `chat`
precision *rose* from 0.51 to 0.97, because `rag` queries stopped leaking into `chat`. Overall
accuracy went 0.80 to 0.98, calibration error fell below the synthetic level, and the model now
clears a 5% error budget at full coverage. The other classes (`summarize`, `agent`, `code`) stayed
at 0.99–1.00, so the real data helped the weak class without disturbing the strong ones.

### Does it generalize, or did it just memorize MS MARCO?

A fair objection: the real training `rag` rows and the real eval `rag` rows are both MS MARCO, so a
high recall could mean the model learned MS MARCO's phrasing rather than the concept. So we re-ran
the evaluation with the `rag` class drawn from a completely different dataset — **HotpotQA**,
multi-hop questions over Wikipedia paragraphs — while reusing the already-trained models unchanged.
Training `rag` was MS MARCO; eval `rag` was HotpotQA; the two never overlap.

![rag augmentation results](assets/rag_experiment_summary.png)

The augmented model scored **1.00 `rag` recall on HotpotQA**, a dataset it never trained on, at 0.99
`chat` precision and 0.988 overall accuracy. The synthetic-only model reached 0.78 on HotpotQA
(HotpotQA's longer context gives a stronger metadata signal than MS MARCO, so even it does better
there), and the released model 0.37. The augmented model's lead over the other two is the same
out-of-distribution as in-distribution, which means the fine-tune learned the chat-vs-`rag` boundary
rather than a dataset artifact.

![augmented confusion, MS MARCO](assets/confusion_augmented_msmarco.png)

![augmented confusion, HotpotQA](assets/confusion_augmented_hotpotqa.png)

*The augmented model's `workload` confusion on in-distribution (MS MARCO) and out-of-distribution
(HotpotQA) `rag`. Both are near-diagonal; the `rag` row that was empty for the base model is now
full.*

The lesson generalizes past this one class. When a routing class is hard because its signal is
subtle, a few hundred real labeled examples of that class can be worth far more than more synthetic
data. The cost here was about a dollar of labeling and one extra fine-tune.

## Why a decision model, not just prompt a chat model?

The obvious objection: why not prompt a capable chat model to route? We ran exactly that — a
frontier chat model, prompted to pick the workload for 200 dev requests:

| router | accuracy (`workload`) | latency (p50) | per-token cost | calibrated confidence |
|---|---:|---:|:---:|:---:|
| Frontier chat model (prompted) | 0.945 | ~1,160 ms | yes (~256 in-tok/request) | no |
| released decider, zero-shot | 0.943 | ~100 ms | none | needs recalibration |
| **fine-tuned decider (2B)** | **0.999** | **~100 ms** | **none** | **yes** |

Two things stand out. Out of the box the 2B decision model already **matches** the frontier chat
model on this task (0.943 vs 0.945) — at roughly 10× lower latency and no per-token cost. After
fine-tuning it **beats** the chat model (0.999 vs 0.945) while staying fast, effectively free per
call, and — the part prompting can't give you — **calibrated**, so you can threshold on its
confidence. The chat model returns a bare label; its "confidence" is whatever it says, if you ask.

At ~256 input tokens per request that's on the order of $0.85 per 1,000 routing calls at list
prices, plus a second of added latency — versus a routing layer that's effectively free and runs
in ~100 ms. At real volume that gap is the whole point. (Decider latency is the published Strands
figure on a consumer GPU; our eval serves the E2B model on GPU.)

## What it cost

Fine-tuning a decision model is a data problem, not a training-from-scratch problem, and the bill
reflects that.

| stage | where it runs | instance | time | cost basis |
|---|---|---|---|---|
| Data generation + labeling | Amazon Bedrock (Converse API) | n/a (API) | minutes | a few dollars total — frontier model generates ~5,000 requests, a stronger frontier model labels + verifies |
| Fine-tune + calibrate + evaluate | Amazon SageMaker training job | `ml.g7.2xlarge` (1 GPU) | < 1 hour wall-clock, peak GPU memory < 20 GB | one instance-hour |
| Inference (per decision) | single GPU, one forward pass | 1 GPU | see note | no per-token cost |

*Latency note: a decision is a single forward pass of a 2B model, which the Strands team reports at
roughly 100 ms on a consumer GPU; our evaluation serves the E2B model on GPU for scoring but does not
publish a production latency measurement. A production deployment should measure end-to-end latency
on its own serving instance (instance type, batch size, concurrency) and report that number rather
than relying on the published figure.*

## Honest limitations, and what we'd do next

This is a worked example on public data, not a deployed system, and a careful reader should hold it
to that standard:

- **Labels are model-gold, not human.** "Accuracy" means agreement with a strong model, not with a
  human. Auditing ~50–100 dev rows by hand would validate that the gold isn't systematically off.
- **Synthetic traffic — checked against real.** The headline numbers are on LLM-generated data,
  which is more rule-consistent than real logs. We validated on a balanced 500-prompt real mix (100
  per class from WildChat, CodeAlpaca, MS MARCO, GovReport, and xLAM; see "Does it hold on real
  traffic?"): the accuracy gap holds (0.830 vs 0.742), and a post-hoc isotonic layer fit on 250 real
  calibration rows brings real-traffic ECE to ~0.03 with zero confident errors. The one real weak
  spot, the `rag`/`chat` boundary, closes with a small amount of real training data (see the
  augmentation experiment): a few hundred real `rag` examples take recall from 0.15 to 0.99, and the
  gain holds on a different rag dataset.
None of these change the core finding; they would harden it.

## Takeaway

You don't need to train a model from scratch to get fast, calibrated, in-house routing. Take an
open decision model, generate a few thousand gold-labeled examples of *your* taxonomy with a
frontier model, fine-tune on one GPU, and recalibrate. For crisp routing decisions it's a clear
win — more accurate and, more importantly, honestly confident. Just measure per question, because
the same model that routes perfectly will also, on a fuzzier question, be confidently wrong — and
the only way you'd know is to look.

## About the authors

**Amin Dashti** is a Senior Data Scientist and researcher at AWS, where he works on post-training and
model customization — reinforcement learning, fine-tuning, and knowledge distillation to adapt large
models and compress their capability into smaller, deployable ones. He has over eight years of
experience building and deploying machine learning systems across computer vision, natural language
processing, and statistical inference for financial systems. He holds a PhD in theoretical physics,
which shapes how he approaches model behavior and evaluation.

**Giuseppe Zappia** is a Principal GenAI Specialist Solutions Architect at AWS, focused on helping
large enterprises design and deploy generative AI solutions on AWS. He has over 20 years of
experience as a full stack software engineer and has spent the past 7 years at AWS focused on the
field of AI.

**Kanwaljit Khurmi** — author bio to be added.
