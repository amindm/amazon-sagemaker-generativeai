# Logit-Based Knowledge Distillation — SageMaker example

Logit-matching companion to the sequence-level KD (SeqKD) example. Distills a **Qwen3-32B
teacher** into a **Qwen3-1.7B student** by matching the teacher's next-token
*distribution* (soft targets) over the assistant/completion span, not just its
generated text. Task is unchanged: retail appliance fit-for-purpose reasoning
(good_fit / partial_fit / poor_fit), reusing the SeqKD project's data and eval harness.

## Two approaches, one objective

Both minimize the same KL objective against the same teacher. They differ only in
*where the teacher's logits come from*, which changes cost/hardware/iteration shape —
not (materially) student quality. The example runs **both** so the tradeoff is measured.

| | **Live — co-resident (live teacher)** | **Offline — precomputed top-k logits** |
|---|---|---|
| Teacher forward passes | every step, every epoch | **once**, offline |
| GPU memory in training | teacher(32B) **+** student → big multi-GPU box | student only → small box |
| Step speed | slower (waits on 32B forward) | faster (logits loaded from disk) |
| Extra storage | none | top-k logits per token (GBs) |
| Multi-epoch / HP sweeps / student-size sweeps | re-runs teacher every time | amortized — teacher runs once |
| Fidelity | exact full-vocab distribution | top-k approximation (k tunable, default 64) |
| Pipeline complexity | one job | precompute job + a train job + a stored artifact |

Rule of thumb: **live** if you'll train once; **offline** if you'll iterate (and offline makes a
student-size sweep dramatically cheaper — precompute once, train each size on a small box).

## Files

```
5-logit-kd/
  # --- experiment-phase notebooks (import shared modules via ../shared bootstrap) ---
  03 - Logit-KD Live.ipynb            # live: co-resident live-teacher job (run once)
  02 - Logit-KD Precompute.ipynb      # offline: precompute once + k=8/k=128 low-cost trains
  01 - Logit-KD Starter.ipynb   # overview/index (markdown only, launches nothing)
  src/
    train.py                          # student trainer; --logit-source {live,precomputed}, --top-k
    precompute_teacher_logits.py      # offline: run the teacher once, store top-k logits
    requirements.txt                  # HF stack + peft/hf_transfer pinned for the training container
  data/                               # train/val/test.jsonl PROJECTED from ../2-teacher-student-selection/data/dataset.jsonl

../shared/   kd_common.py, kd_eval.py, kd_serve.py, seqkd_utils/  (imported via ../shared bootstrap)
../2-teacher-student-selection/data/  dataset.jsonl (shared superset), teacher_config.json (chosen teacher)
```

### Consumes the shared pipeline artifacts
This stage reads the **shared dataset** `../2-teacher-student-selection/data/dataset.jsonl` and projects it into
logit-KD's training file: `{messages:[user, assistant=teacher_reasoning], reference_verdict}`.
Logit KD distills from the teacher's **logits** (not the text), but the file still carries the
completion span the KL loss operates over — so the format matches SeqKD's; the difference is the
loss, not the data. The teacher id comes from `../2-teacher-student-selection/data/teacher_config.json`.

Behavior modules live in `../shared` and are imported via the first-cell bootstrap
(`import sys; sys.path.insert(0, "../shared")`), so config never drifts across the pipeline.

### Experiment workflow (parallel)
The two approaches live in **separate notebooks** for workflow ergonomics — independent kernel
state and independent cost/attention (the live approach is a single high-cost run to supervise; the
offline approach is the low-cost, iterate-often loop). The training jobs run remotely on SageMaker, so both run in parallel
regardless of notebook count; the split is for iteration comfort.

**Framing of the eventual write-up is results-driven:**
- If **live > offline**: propose offline first, then show the live approach's improvement.
- If **offline >= live**: show the live approach first, then that offline matches it with fewer resources,
  and use the **top-k curve** to show how the approximation knob trades off.

### Top-k sweep from a single teacher run
`02 - Logit-KD Precompute.ipynb` precomputes a generous `PRECOMPUTE_TOP_K` (128) **once**,
then trains students at k ∈ {8, 128} by **truncating** the stored logits (a wider sweep found
k-insensitivity, so it was trimmed to two sanity-check arms)
(`train.py` slices `[:, :, :k]`). `torch.topk` returns descending-sorted values, so
truncation keeps the highest-probability entries — verified. The whole quality-vs-k curve
therefore costs one teacher run.

## How it runs (no `@remote`, no managed SFTTrainer)

Logit KD needs a custom KL loss and (for A) the teacher in the loop — neither fits the
managed `SFTTrainer`. We use **`sagemaker.train.ModelTrainer`** (SDK v3) with a custom
container image + our own `src/train.py`. Verified against the installed SDK:

- `Mode.SAGEMAKER_TRAINING_JOB`, `Compute`, `SourceCode`, `InputData`,
  `OutputDataConfig`, `StoppingCondition` all live in `sagemaker.train` /
  `sagemaker.train.configs`.
- **Flexible training-plan ARN** is a first-class field: `Compute(training_plan_arn=...)`.
  Set `TRAINING_PLAN_ARN` in the config cell to your reserved-capacity plan, or `None`
  for on-demand.
- Training image: `pytorch-training:2.8.0-gpu-py312-cu129-ubuntu22.04-sagemaker-v1.28`.

### Run order
1. **Upload data** (config cells).
2. **Live**: launch `trainer_A` (`--logit-source live`) against `INSTANCE_PREFERENCES_A`
   — an ordered instance-preference list (S4-10) of boxes that hold 32B + 1.7B
   (e.g. `[(g6e.12xlarge, RESERVED_CAPACITY_ARN), (p4d.24xlarge, None), (p5.48xlarge, None)]`);
   SageMaker launches the first with capacity. No precompute needed.
3. **Offline**: run the **precompute** job once (32B teacher → S3 top-k logits),
   then launch `trainer_B` (`--logit-source precomputed`) against the small-box
   `INSTANCE_PREFERENCES_B` (e.g. `[(g5.2xlarge, None), (g6.2xlarge, None), (g6e.2xlarge, None)]`).
   Re-run `trainer_B` freely for epochs/LR/other student sizes without re-running the teacher.

Every `train(...)` call in the notebook ships with `dry_run=True` so you can validate
config/inputs without launching. Remove it (and set `wait=True`) to run for real.

## Stored-logit contract (live/offline alignment)

`precompute_teacher_logits.py` writes, and `train.py`'s `PrecomputedTeacher` reads:

```
topk_indices.pt   LongTensor  [N_rows, T_max, k]   # vocab indices of the top-k
topk_values.pt    FloatTensor [N_rows, T_max, k]   # teacher logits (fp16)
meta.json         {"top_k","vocab_size","rows","t_max"}
```

Rows are aligned by **train.jsonl line index**. Reconstruction scatters the top-k
values back to their vocab positions and fills the rest with `-1e4`, so softmax mass sits
on the stored top-k. **Tokenization must match** between precompute and train (same
tokenizer, chat template, `max_seq_len`) — we use the *student* tokenizer in both.

**Validity precondition:** teacher and student must share a vocabulary. Verified for this
pair — Qwen3-32B and Qwen3-1.7B have identical tokenizer/vocab (151643). If you swap in a
teacher from another family, logit KD is no longer directly valid and you'd need vocab
projection (out of scope here).

## KD loss

`loss = alpha * KL(teacher || student, T) * T^2 + (1 - alpha) * CE(hard labels)`,
computed only on shifted completion positions (`labels != -100`). Defaults `alpha=0.8`,
`T=2.0`. Teacher logits are detached soft targets. Student uses LoRA by default.

Verified on CPU (no GPU/teacher needed): loss finite + differentiable, all-masked batch
→ 0, prompt span masked to `-100`, completion tokens carry labels, collator pads
consistently, precomputed scatter places top-k values at the right indices.

## Evaluation & human review

Logit-KD students reuse the **SeqKD four-arm eval + Claude judge + human-review harness**
(the project's primary, blocking usability check, R-01). Deploy each student
(live, offline) and run them through the identical scoring/verdict/human-review
path so results sit on the same axes as the SeqKD arms. Expected: live ≈ offline on quality; the
informative delta is the **cost/time/storage** table (notebook section 5).

## Teacher: shared with SeqKD (no mismatch)

This stage uses the **single teacher chosen in stage 2** (`../2-teacher-student-selection/data/teacher_config.json`)
— the same teacher stage 3 (SeqKD) uses. The judge eval selected **Qwen3-32B**, which is also
hardware-friendly enough to serve as the live approach's co-resident teacher. Because both techniques
share one teacher, a SeqKD-vs-logit-KD comparison reflects the **method**, not teacher capacity
— the earlier 235B-vs-32B mismatch caveat no longer applies.

> Note: the shared `dataset.jsonl` is not shipped in the repo — run stage 2 (`2-teacher-student-selection`) with
> `RUN_SELECTION=True` to generate it from the chosen 32B teacher. This stage requires it and will
> prompt you to run stage 2 first if it is missing.

## Status

Scripts compile and their core logic is unit-tested on CPU; the notebooks validate (nbformat)
and consume the shared stage-2 dataset + `teacher_config.json` via the `../shared` bootstrap.
End-to-end training/eval requires the reserved multi-GPU instance. Treat memory/sharding of the
teacher for the live approach as the first thing to validate on real hardware.
