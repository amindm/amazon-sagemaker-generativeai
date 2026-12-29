#!/usr/bin/env python
"""Logit-based knowledge distillation entrypoint for SageMaker Training.

Runs as the ``entry_script`` of a ``sagemaker.train.ModelTrainer`` job (custom
container path, NOT the managed SFTTrainer). It distills a large Qwen3 *teacher*
into a small Qwen3 *student* by matching the teacher's next-token distribution
(soft targets) over the assistant/completion span, in addition to the standard
hard-label cross-entropy.

Two teacher-logit sources are supported via ``--logit-source``:

  live         Live approach. The 32B teacher is loaded into the SAME job and does a
               forward pass every step to produce full-vocabulary soft targets.
               Exact, but needs a big multi-GPU box that holds teacher + student.

  precomputed  Offline (precompute) approach. The teacher never runs here. Per-token top-k teacher
               logits produced offline by ``precompute_teacher_logits.py`` are
               streamed from the ``teacher_logits`` input channel and scattered
               back into a full-vocab tensor. Trains on a small student-sized box.

Both paths share the student model, tokenizer, data pipeline, KD loss, and
checkpointing — only where the teacher distribution comes from differs. That is
the whole point of the example: same objective, two operational shapes.

SageMaker channel / env conventions used here:
  SM_CHANNEL_TRAIN            -> training data (train.jsonl)
  SM_CHANNEL_TEACHER_LOGITS   -> precomputed top-k logits (approach B only)
  SM_MODEL_DIR                -> final artifacts (uploaded to S3 on success)
  SM_OUTPUT_DATA_DIR          -> extra outputs
  SM_NUM_GPUS                 -> visible GPU count
Hyperparameters arrive as CLI flags (ModelTrainer passes them as --key value).
"""

import argparse
import json
import logging
import math
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kd_models as KM   # model-family plumbing (Qwen3 / GPT-OSS); copy of shared/kd_models.py

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("logit-kd")

# SageMaker forwards the container's stdout to CloudWatch, but Python BLOCK-buffers stdout when it
# is not a TTY (which it isn't in a training job) — so log lines can arrive late or, if the job
# errors, be lost entirely. That is the usual reason "loss never showed up in the logs". Force the
# stream unbuffered and flush after every emit so every step line reaches CloudWatch promptly.
try:
    sys.stdout.reconfigure(line_buffering=True)   # py3.7+: flush stdout per line
except Exception:
    pass


class _FlushHandler(logging.StreamHandler):
    def emit(self, record):
        super().emit(record)
        try:
            self.flush()
        except Exception:
            pass


for _h in list(logging.getLogger().handlers):
    logging.getLogger().removeHandler(_h)
_fh = _FlushHandler(sys.stdout)
_fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
logging.getLogger().addHandler(_fh)
logging.getLogger().setLevel(logging.INFO)

IGNORE_INDEX = -100


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    # Models
    p.add_argument("--student-model-id", default="Qwen/Qwen3-1.7B")
    p.add_argument("--teacher-model-id", default="Qwen/Qwen3-32B",
                   help="Only loaded when --logit-source live (approach A).")
    # Teacher-logit source: this is the A/B switch.
    p.add_argument("--logit-source", choices=["live", "precomputed"], required=True)
    p.add_argument("--top-k", type=int, default=64,
                   help="Top-k teacher logits kept per token (must match the "
                        "precompute run for approach B; used to cap live KD for A).")
    # KD objective
    p.add_argument("--kd-alpha", type=float, default=0.8,
                   help="Weight on the soft-target KD loss; (1-alpha) on hard CE.")
    p.add_argument("--temperature", type=float, default=2.0,
                   help="Softmax temperature for the KD term.")
    # Training
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--per-device-batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--max-train-rows", type=int, default=0,
                   help="Train on the FIRST N rows of train.jsonl (0 = all). Precompute uses the same "
                        "first-N slice, so stored teacher logits stay index-aligned.")
    p.add_argument("--use-lora", type=int, default=1)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--bf16", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    # MLflow tracking (optional): logs loss/kd/ce/lr per step to the same MLflow app SeqKD uses,
    # so all three arms' training curves land in one place. No-op if --mlflow-arn is empty.
    # The ARN is supplied by the notebook (kept out of this reusable script), like SeqKD's config.
    p.add_argument("--mlflow-arn", default=os.environ.get("MLFLOW_TRACKING_ARN", ""),
                   help="SageMaker MLflow tracking-server ARN; empty disables MLflow logging.")
    p.add_argument("--mlflow-run-name", default=os.environ.get("MLFLOW_RUN_NAME", "logit-kd"))
    # Channels / dirs (fall back to SageMaker env vars)
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    p.add_argument("--val-dir", default=os.environ.get("SM_CHANNEL_VAL", ""),
                   help="Validation channel (val.jsonl). Empty disables validation-loss tracking.")
    p.add_argument("--teacher-logits-dir",
                   default=os.environ.get("SM_CHANNEL_TEACHER_LOGITS", ""))
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class ChatKDDataset(Dataset):
    """Chat records -> (input_ids, labels) with labels masked to the assistant span.

    For approach B, each record is additionally aligned to a row of precomputed
    top-k teacher logits (same tokenization, produced by the precompute script),
    referenced by line index. We keep the record's completion-token positions so
    the collator can line up teacher soft targets with student positions.
    """

    def __init__(self, path, tokenizer, max_seq_len):
        self.tok = tokenizer
        self.max_seq_len = max_seq_len
        self.rows = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.rows.append(json.loads(line))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        msgs = self.rows[i]["messages"]
        # Prompt = everything up to (and including) the final user turn.
        # Completion = the final assistant turn (the reasoning+verdict we distill).
        assert msgs[-1]["role"] == "assistant", "last turn must be assistant"
        prompt_msgs = msgs[:-1]
        mid = getattr(self.tok, 'name_or_path', '')
        prompt_ids = KM.apply_template(self.tok, prompt_msgs, model_id=mid, add_generation_prompt=True)
        full_ids = KM.apply_template(self.tok, msgs, model_id=mid, add_generation_prompt=False)
        full_ids = full_ids[: self.max_seq_len]
        labels = list(full_ids)
        # Mask the prompt span: only assistant/completion tokens carry loss.
        n_prompt = min(len(prompt_ids), len(full_ids))
        for j in range(n_prompt):
            labels[j] = IGNORE_INDEX
        return {
            "row_index": i,
            "input_ids": full_ids,
            "labels": labels,
        }


def make_collator(pad_id):
    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn, row_idx = [], [], [], []
        for b in batch:
            ids = b["input_ids"]
            lab = b["labels"]
            pad = maxlen - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            labels.append(lab + [IGNORE_INDEX] * pad)
            attn.append([1] * len(ids) + [0] * pad)
            row_idx.append(b["row_index"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "row_index": torch.tensor(row_idx, dtype=torch.long),
        }
    return collate


# --------------------------------------------------------------------------- #
# Teacher-logit sources (the A/B split)
# --------------------------------------------------------------------------- #
class LiveTeacher:
    """Live approach: full-vocab teacher soft targets computed on the fly."""

    def __init__(self, model_id, device, bf16):
        log.info("Loading LIVE teacher %s (approach A)", model_id)
        _kw = KM.load_kwargs(model_id, torch.bfloat16 if bf16 else torch.float16)
        _n = torch.cuda.device_count()
        # Co-resident with the student: keep GPU 0 for the student, shard the teacher over the rest.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", max_memory=KM.teacher_max_memory(_n), **_kw)
        self.model.eval()
        for pth in self.model.parameters():
            pth.requires_grad_(False)

    @torch.no_grad()
    def logits(self, input_ids, attention_mask):
        # Returns full-vocab teacher logits [B, T, V] on the input device.
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits


class PrecomputedTeacher:
    """Offline (precompute) approach: stream stored top-k teacher logits, scatter to full vocab.

    Storage format written by precompute_teacher_logits.py:
      <dir>/topk_indices.pt  -> LongTensor [N_rows, T_max, k]
      <dir>/topk_values.pt   -> FloatTensor[N_rows, T_max, k]  (teacher logits)
      <dir>/meta.json        -> {"top_k", "vocab_size", "rows", "t_max"}
    Rows are aligned to the training file line index (row_index in the batch).
    """

    def __init__(self, logits_dir, vocab_size, device, use_top_k=None):
        meta = json.load(open(os.path.join(logits_dir, "meta.json")))
        self.stored_k = meta["top_k"]
        # Allow training on a SMALLER k than was stored, by truncation. torch.topk
        # (used by the precompute) returns values sorted descending, so [:, :, :k]
        # keeps the highest-probability entries — this powers the top-k sweep from
        # a single precompute run. use_top_k=None means use everything stored.
        self.top_k = self.stored_k if use_top_k is None else min(use_top_k, self.stored_k)
        if use_top_k and use_top_k > self.stored_k:
            log.warning("requested top-k %d > stored %d; capping at stored",
                        use_top_k, self.stored_k)
        self.vocab_size = vocab_size
        self.device = device
        # mmap so we don't load the whole tensor into RAM at once.
        self.idx = torch.load(os.path.join(logits_dir, "topk_indices.pt"),
                              map_location="cpu", mmap=True)
        self.val = torch.load(os.path.join(logits_dir, "topk_values.pt"),
                              map_location="cpu", mmap=True)
        log.info("Loaded precomputed teacher logits: stored top-%d, using top-%d, %d rows (approach B)",
                 self.stored_k, self.top_k, self.idx.shape[0])

    def logits(self, input_ids, attention_mask, row_index):
        # Rebuild a full-vocab logit tensor from stored top-k, filling the rest
        # with a large negative so softmax mass sits on the stored top-k.
        # bf16: the stored values are fp16 and the loss upcasts to fp32 only for
        # the softmax/KL reduction, so a wide fp32 tensor here buys nothing but
        # doubles memory. bf16's exponent range covers the -1e4 sentinel safely.
        B, T = input_ids.shape
        k = self.top_k
        full = input_ids.new_full((B, T, self.vocab_size), -1e4, dtype=torch.bfloat16)
        for bi in range(B):
            r = int(row_index[bi])
            idx = self.idx[r, :T, :k].to(self.device)          # [T, k] (truncated)
            val = self.val[r, :T, :k].to(self.device).bfloat16()
            full[bi].scatter_(1, idx, val)
        return full


# --------------------------------------------------------------------------- #
# KD loss
# --------------------------------------------------------------------------- #
def kd_loss(student_logits, teacher_logits, labels, temperature, alpha):
    """Combined loss: alpha * KL(teacher||student) + (1-alpha) * hard CE.

    KD and CE are both computed on the shifted, completion-only positions
    (labels != IGNORE_INDEX). Teacher logits are detached soft targets.
    """
    # Shift for next-token prediction.
    s = student_logits[:, :-1, :]
    t = teacher_logits[:, :-1, :]
    lab = labels[:, 1:]

    mask = lab != IGNORE_INDEX                        # [B, T-1]
    if mask.sum() == 0:
        return student_logits.sum() * 0.0, {"kd": 0.0, "ce": 0.0}

    s_sel = s[mask]                                   # [N, V]
    t_sel = t[mask].detach()
    lab_sel = lab[mask]                               # [N]

    # Upcast ONLY the small selected [N, V] slices to fp32 for the softmax/KL/CE
    # reduction. This is where 16-bit can lose precision (softmax normalization +
    # KL accumulation over a 151k vocab), so we keep the reduction in fp32 while
    # the wide [B, T, V] tensors upstream stay bf16 — fp32-equivalent stability at
    # bf16 memory. Teacher targets are fp16-sourced anyway; no quality is lost.
    s_sel = s_sel.float()
    t_sel = t_sel.float()

    # Soft-target KD (temperature-scaled). T^2 keeps gradient magnitude stable.
    log_p_s = F.log_softmax(s_sel / temperature, dim=-1)
    p_t = F.softmax(t_sel / temperature, dim=-1)
    kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature ** 2)

    # Hard-label CE against the reference completion.
    ce = F.cross_entropy(s_sel, lab_sel)

    loss = alpha * kd + (1.0 - alpha) * ce
    return loss, {"kd": float(kd.detach()), "ce": float(ce.detach())}


@torch.no_grad()
def validate(student, val_dl, device):
    """Mean hard-label CE on the completion span over the whole val set. Approach-independent
    (no teacher logits needed), so the val curve is comparable across A and B. Returns None if
    there is no val data."""
    if val_dl is None:
        return None
    was_training = student.training
    student.eval()
    total, n_tok = 0.0, 0
    for batch in val_dl:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = student(input_ids=input_ids, attention_mask=attn).logits
        s = logits[:, :-1, :]
        lab = labels[:, 1:]
        mask = lab != IGNORE_INDEX
        if mask.sum() == 0:
            continue
        ce = F.cross_entropy(s[mask].float(), lab[mask], reduction="sum")
        total += float(ce)
        n_tok += int(mask.sum())
    if was_training:
        student.train()
    return total / max(n_tok, 1)


# --------------------------------------------------------------------------- #
# Train
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Args: %s", vars(args))
    log.info("Device: %s | GPUs: %s", device, os.environ.get("SM_NUM_GPUS", "?"))

    # Optional MLflow tracking: mirrors SeqKD's managed-trainer curves for the custom logit-KD path,
    # so all arms' loss curves + hyperparameters land in one MLflow app. Fully guarded — any failure
    # (missing package, bad ARN) degrades to "no tracking" without failing the (expensive) job.
    mlflow = None
    if args.mlflow_arn:
        try:
            import mlflow as _mlflow
            _mlflow.set_tracking_uri(args.mlflow_arn)
            _mlflow.set_experiment("logit-kd")
            _mlflow.start_run(run_name=args.mlflow_run_name)
            _mlflow.log_params({
                "logit_source": args.logit_source, "student": args.student_model_id,
                "top_k": args.top_k, "kd_alpha": args.kd_alpha, "temperature": args.temperature,
                "epochs": args.epochs, "lr": args.lr, "grad_accum": args.grad_accum,
                "per_device_batch_size": args.per_device_batch_size, "max_seq_len": args.max_seq_len,
                "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "use_lora": args.use_lora,
            })
            mlflow = _mlflow
            log.info("MLflow tracking enabled -> %s (experiment=logit-kd, run=%s)",
                     args.mlflow_arn, args.mlflow_run_name)
        except Exception as e:  # never let tracking break training
            # LOUD: a silent 404 here (e.g. an old sagemaker-mlflow that cannot resolve an
            # mlflow-app ARN) previously hid the fact that NOTHING was logged. Make it unmissable.
            log.warning("=" * 70)
            log.warning("MLflow tracking DISABLED — this run will log NO metrics/curves.")
            log.warning("  reason: %s: %s", type(e).__name__, e)
            log.warning("  arn=%s  (check sagemaker-mlflow supports this ARN type)", args.mlflow_arn)
            log.warning("=" * 70)
            mlflow = None

    tok = AutoTokenizer.from_pretrained(args.student_model_id, trust_remote_code=True)
    KM.make_deterministic(tok, args.student_model_id)   # pinned Harmony date -> stable token ids
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Student (GPT-OSS: MXFP4 dequantized to bf16; placed on GPU 0)
    student = AutoModelForCausalLM.from_pretrained(
        args.student_model_id, device_map=KM.student_device_map(args.student_model_id),
        **KM.load_kwargs(args.student_model_id, torch.bfloat16 if args.bf16 else torch.float32))
    student.gradient_checkpointing_enable()

    if args.use_lora:
        from peft import get_peft_model
        lcfg = KM.lora_config(args.student_model_id, args.lora_r, args.lora_alpha)
        student = get_peft_model(student, lcfg)
        student.print_trainable_parameters()

    # Data
    train_path = os.path.join(args.train_dir, "train.jsonl")
    ds = ChatKDDataset(train_path, tok, args.max_seq_len)
    if args.max_train_rows and args.max_train_rows < len(ds.rows):
        ds.rows = ds.rows[: args.max_train_rows]
        log.info("max-train-rows: training on the first %d rows", len(ds.rows))
    dl = DataLoader(
        ds, batch_size=args.per_device_batch_size, shuffle=True,
        collate_fn=make_collator(tok.pad_token_id),
    )
    log.info("Train rows: %d", len(ds))

    # Optional validation set (val.jsonl on the --val-dir channel). Used to compute a held-out
    # loss during training so an overfitting/repetition trend is visible as a val curve. We score
    # val with HARD-LABEL CE on the completion span only — the same for approach A and B, so the
    # val curve is directly comparable across arms and does not depend on teacher logits being
    # available for the val rows (approach B's precomputed logits cover only the train rows).
    val_dl = None
    if args.val_dir:
        val_path = os.path.join(args.val_dir, "val.jsonl")
        if os.path.exists(val_path):
            val_ds = ChatKDDataset(val_path, tok, args.max_seq_len)
            val_dl = DataLoader(
                val_ds, batch_size=args.per_device_batch_size, shuffle=False,
                collate_fn=make_collator(tok.pad_token_id),
            )
            log.info("Val rows: %d (val_loss = hard-label CE on completion span)", len(val_ds))
        else:
            log.warning("--val-dir set (%s) but val.jsonl not found; validation disabled.",
                        args.val_dir)

    # Teacher-logit source (the A/B branch)
    vocab_size = student.config.vocab_size if hasattr(student, "config") \
        else student.base_model.config.vocab_size
    if args.logit_source == "live":
        teacher = LiveTeacher(args.teacher_model_id, device, args.bf16)
        precomp = None
    else:
        if not args.teacher_logits_dir or not os.path.isdir(args.teacher_logits_dir):
            raise ValueError(
                "--logit-source precomputed requires the teacher_logits channel "
                f"(got {args.teacher_logits_dir!r}). Run precompute first (approach B)."
            )
        teacher = None
        precomp = PrecomputedTeacher(args.teacher_logits_dir, vocab_size, device,
                                     use_top_k=args.top_k)

    # Optim
    opt = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad], lr=args.lr,
    )
    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(
        opt, int(total_steps * args.warmup_ratio), total_steps,
    )

    # Log the training PLAN up front so the CloudWatch logs always explain the run, even if it
    # errors before the first optimizer step. (If total_steps is tiny, sparse step-logging could
    # otherwise print nothing at all.)
    log.info("Train plan: rows=%d batch=%d grad_accum=%d -> %d optimizer steps/epoch, "
             "%d epochs, %d total steps | lr=%.2e alpha=%.2f T=%.1f source=%s",
             len(ds), args.per_device_batch_size, args.grad_accum, steps_per_epoch,
             args.epochs, total_steps, args.lr, args.kd_alpha, args.temperature, args.logit_source)
    LOG_EVERY = 10  # optimizer steps

    student.train()
    global_step = 0
    _running = 0.0  # running mean loss between log points
    for epoch in range(args.epochs):
        opt.zero_grad()
        _epoch_loss_sum, _epoch_n = 0.0, 0
        for step, batch in enumerate(dl):
            input_ids = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            s_out = student(input_ids=input_ids, attention_mask=attn)
            student_logits = s_out.logits

            if args.logit_source == "live":
                # Keep teacher logits in bf16; kd_loss upcasts the small selected
                # slice to fp32 for the reduction (consistent with approach B).
                teacher_logits = teacher.logits(input_ids, attn).to(device)
            else:
                teacher_logits = precomp.logits(input_ids, attn, batch["row_index"])

            loss, parts = kd_loss(
                student_logits, teacher_logits, labels,
                args.temperature, args.kd_alpha,
            )
            (loss / args.grad_accum).backward()
            _running += float(loss)
            _epoch_loss_sum += float(loss); _epoch_n += 1

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in student.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                global_step += 1
                # Log the FIRST step and every LOG_EVERY steps — guarantees loss lines appear even
                # for short runs, and gives a running mean so a single noisy step doesn't mislead.
                if global_step == 1 or global_step % LOG_EVERY == 0:
                    log.info(
                        "epoch %d step %d/%d loss %.4f (kd %.4f ce %.4f) lr %.2e",
                        epoch, global_step, total_steps, float(loss),
                        parts["kd"], parts["ce"], sched.get_last_lr()[0],
                    )
                    if mlflow is not None:
                        try:
                            mlflow.log_metrics({
                                "loss": float(loss), "kd": parts["kd"], "ce": parts["ce"],
                                "lr": sched.get_last_lr()[0], "epoch": epoch,
                            }, step=global_step)
                        except Exception:
                            pass  # tracking must never interrupt training

        # Per-epoch summary — a stable signal (mean loss over the epoch) that is robust to noisy
        # single steps and always prints once per epoch even if step-logging is sparse.
        _epoch_mean = _epoch_loss_sum / max(_epoch_n, 1)
        log.info("epoch %d complete: mean loss %.4f over %d batches", epoch, _epoch_mean, _epoch_n)
        # Held-out validation loss (CE on completion) — the overfitting signal: if val_loss rises
        # while train loss falls, the student is memorizing/degenerating rather than generalizing.
        _val = validate(student, val_dl, device)
        if _val is not None:
            log.info("epoch %d validation: val_loss %.4f", epoch, _val)
        if mlflow is not None:
            try:
                mlflow.log_metric("epoch_mean_loss", _epoch_mean, step=epoch)
                if _val is not None:
                    mlflow.log_metric("val_loss", _val, step=global_step)
            except Exception:
                pass

    # Save
    os.makedirs(args.model_dir, exist_ok=True)
    log.info("Saving student to %s", args.model_dir)
    student.save_pretrained(args.model_dir)
    tok.save_pretrained(args.model_dir)
    with open(os.path.join(args.model_dir, "kd_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    log.info("Done.")

    if mlflow is not None:
        try:
            mlflow.end_run()
        except Exception:
            pass


if __name__ == "__main__":
    main()
