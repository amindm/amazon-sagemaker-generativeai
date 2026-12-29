#!/usr/bin/env python
"""On-policy knowledge-distillation entrypoint for SageMaker Training (GKD).

Runs as the ``entry_script`` of a ``sagemaker.train.ModelTrainer`` job (custom
container path, NOT the managed SFTTrainer), on a box that holds the teacher AND
the student co-resident — same hardware shape as stage-5's *live* arm.

Where this differs from stage-5 logit KD (and why it needs its own stage):

  * **Off-policy (stage 5):** the sequences the KL runs over are FIXED ahead of
    time — the teacher's own reasoning text. The student never generates during
    training; it only matches the teacher's distribution on the teacher's tokens.
  * **On-policy (this stage):** the STUDENT samples its own completion each step
    (a rollout), the teacher scores the student's tokens, and the loss is a
    divergence between the two distributions ON THE STUDENT'S OWN TOKENS. This is
    the central idea of on-policy distillation / GKD (Agarwal et al., 2023): train
    the student where IT actually puts probability mass, not only where the teacher
    does, which removes the train/inference exposure-bias mismatch SeqKD and
    off-policy logit KD both carry.

Because the sequences are the student's samples — unknown until generation — there
is **no precompute shortcut**: the teacher MUST be live/co-resident. That is the
one hard cost of on-policy KD, and it is why this stage inherits stage-5-live's box.

GKD framing (one knob generalises both techniques):
  --lambda-onpolicy  fraction of steps that use a STUDENT rollout (on-policy).
                     1.0 = pure on-policy (default). 0.0 = pure off-policy, which
                     reproduces stage-5 live (teacher-text forward-KL + hard CE).
                     0<λ<1 = the GKD mixture.
  --divergence       the on-policy divergence: reverse_kl (default; mode-seeking,
                     the canonical on-policy choice), forward_kl, or jsd(beta).

The teacher is loaded exactly like stage-5's LiveTeacher; the student, tokenizer,
data pipeline, LoRA, checkpointing and the off-policy loss are the same as stage 5
— only the on-policy rollout + divergence are new. The teacher id is passed in by
the notebook from stage-2's teacher_config.json, so 32B vs 235B is a config change,
never a code change.

SageMaker channel / env conventions:
  SM_CHANNEL_TRAIN   -> training data (train.jsonl)
  SM_CHANNEL_VAL     -> validation data (val.jsonl), optional
  SM_MODEL_DIR       -> final artifacts (uploaded to S3 on success)
  SM_NUM_GPUS        -> visible GPU count
Hyperparameters arrive as CLI flags (ModelTrainer passes them as --key value).
"""

import argparse
import json
import logging
import math
import os
import random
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
log = logging.getLogger("onpolicy-kd")

# SageMaker forwards stdout to CloudWatch, but Python BLOCK-buffers stdout when it is not a TTY
# (which it isn't in a training job), so step lines can arrive late or be lost on an error. Force
# the stream unbuffered and flush after every emit so every step line reaches CloudWatch promptly.
try:
    sys.stdout.reconfigure(line_buffering=True)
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
                   help="HF repo id of the stage-2 chosen teacher (co-resident). The notebook "
                        "passes teacher_hf_id from teacher_config.json; 32B vs 235B is config only.")
    # GKD / on-policy knobs (the new axis vs stage 5)
    p.add_argument("--lambda-onpolicy", type=float, default=1.0,
                   help="Fraction of steps that use a STUDENT rollout (on-policy). 1.0 = pure "
                        "on-policy; 0.0 = pure off-policy (== stage-5 live); 0<λ<1 = GKD mixture.")
    p.add_argument("--divergence", choices=["reverse_kl", "forward_kl", "jsd"],
                   default="reverse_kl",
                   help="On-policy divergence on the student's generated tokens. reverse_kl "
                        "(default) is mode-seeking — the canonical on-policy choice.")
    p.add_argument("--jsd-beta", type=float, default=0.5,
                   help="Generalized-JSD interpolation when --divergence jsd (beta=1 -> forward "
                        "KL, beta=0 -> reverse KL).")
    # Rollout sampling
    p.add_argument("--gen-temperature", type=float, default=1.0,
                   help="Sampling temperature for the student rollout (on-policy exploration).")
    p.add_argument("--gen-top-p", type=float, default=0.95)
    p.add_argument("--gen-max-new-tokens", type=int, default=512,
                   help="Max tokens the student generates per rollout. The dominant throughput "
                        "cost of on-policy KD — keep modest for a reference run.")
    # KD objective (off-policy branch, identical to stage 5)
    p.add_argument("--kd-alpha", type=float, default=0.5,
                   help="Off-policy branch only: weight on the soft-target KD loss; (1-alpha) on "
                        "hard CE. Ignored on on-policy steps (no gold completion to CE against).")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Softmax temperature for the KD/divergence term.")
    # Training
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--per-device-batch-size", type=int, default=1,
                   help="Kept at 1: rollouts are generated one sequence at a time (correct and "
                        "simple; batched left-padded generation is a future optimization).")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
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
    # MLflow tracking (optional) — same app SeqKD/logit-KD use, so all arms land in one place.
    p.add_argument("--mlflow-arn", default=os.environ.get("MLFLOW_TRACKING_ARN", ""),
                   help="SageMaker MLflow tracking-server ARN; empty disables MLflow logging.")
    p.add_argument("--mlflow-run-name", default=os.environ.get("MLFLOW_RUN_NAME", "onpolicy-kd"))
    # Channels / dirs (fall back to SageMaker env vars)
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    p.add_argument("--val-dir", default=os.environ.get("SM_CHANNEL_VAL", ""),
                   help="Validation channel (val.jsonl). Empty disables validation-loss tracking.")
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class ChatKDDataset(Dataset):
    """Chat records -> both views a GKD step may need:

      * prompt_ids       : the user turn templated with add_generation_prompt=True — the input the
                           STUDENT generates from on an on-policy step.
      * input_ids/labels : the full (prompt + teacher-reasoning) sequence with the prompt span
                           masked — the fixed target of an OFF-policy step (identical to stage 5).

    Keeping both means one dataset serves either branch of the λ mixture.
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
        assert msgs[-1]["role"] == "assistant", "last turn must be assistant"
        prompt_msgs = msgs[:-1]
        mid = getattr(self.tok, 'name_or_path', '')
        prompt_ids = KM.apply_template(self.tok, prompt_msgs, model_id=mid, add_generation_prompt=True)
        full_ids = KM.apply_template(self.tok, msgs, model_id=mid, add_generation_prompt=False)[: self.max_seq_len]
        labels = list(full_ids)
        n_prompt = min(len(prompt_ids), len(full_ids))
        for j in range(n_prompt):
            labels[j] = IGNORE_INDEX
        return {
            "row_index": i,
            "prompt_ids": prompt_ids[: self.max_seq_len],
            "input_ids": full_ids,
            "labels": labels,
        }


def make_collator(pad_id):
    """Pads the off-policy view (input_ids/labels). prompt_ids are carried through as a python list
    and consumed one-at-a-time by the rollout path (per-device batch size is 1)."""
    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn, row_idx, prompts = [], [], [], [], []
        for b in batch:
            ids, lab = b["input_ids"], b["labels"]
            pad = maxlen - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            labels.append(lab + [IGNORE_INDEX] * pad)
            attn.append([1] * len(ids) + [0] * pad)
            row_idx.append(b["row_index"])
            prompts.append(b["prompt_ids"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "row_index": torch.tensor(row_idx, dtype=torch.long),
            "prompt_ids": prompts,
        }
    return collate


# --------------------------------------------------------------------------- #
# Teacher (co-resident, live). Identical to stage-5's LiveTeacher.
# --------------------------------------------------------------------------- #
class LiveTeacher:
    """Full-vocab teacher soft targets computed on the fly over whatever tokens it is given —
    the student's generated tokens on an on-policy step, the teacher text on an off-policy step."""

    def __init__(self, model_id, bf16):
        log.info("Loading co-resident teacher %s", model_id)
        _kw = KM.load_kwargs(model_id, torch.bfloat16 if bf16 else torch.float16)
        _n = torch.cuda.device_count()
        # Co-resident with the student: keep GPU 0 for the student, shard the teacher over the rest.
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", max_memory=KM.teacher_max_memory(_n), **_kw)
        self.model.eval()
        for pth in self.model.parameters():
            pth.requires_grad_(False)

    @torch.no_grad()
    def logits(self, input_ids, attention_mask=None):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def offpolicy_kd_loss(student_logits, teacher_logits, labels, temperature, alpha):
    """OFF-policy branch — identical objective to stage-5 logit KD:
    alpha * KL(teacher||student) + (1-alpha) * hard CE, on the fixed completion tokens."""
    s = student_logits[:, :-1, :]
    t = teacher_logits[:, :-1, :]
    lab = labels[:, 1:]
    mask = lab != IGNORE_INDEX
    if mask.sum() == 0:
        return student_logits.sum() * 0.0, {"kd": 0.0, "ce": 0.0}
    s_sel = s[mask].float()
    t_sel = t[mask].detach().float()
    lab_sel = lab[mask]
    log_p_s = F.log_softmax(s_sel / temperature, dim=-1)
    p_t = F.softmax(t_sel / temperature, dim=-1)
    kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature ** 2)
    ce = F.cross_entropy(s_sel, lab_sel)
    loss = alpha * kd + (1.0 - alpha) * ce
    return loss, {"kd": float(kd.detach()), "ce": float(ce.detach())}


def onpolicy_divergence(student_logits, teacher_logits, gen_mask, temperature,
                        divergence, jsd_beta):
    """ON-policy branch — a divergence between teacher and student distributions on the STUDENT'S
    OWN generated tokens (gen_mask marks the completion the student sampled).

    reverse_kl = KL(student || teacher)  (mode-seeking; the canonical on-policy distillation loss)
    forward_kl = KL(teacher || student)  (mass-covering; the off-policy direction, for ablation)
    jsd(beta)  = generalized Jensen-Shannon between the two (beta=1->forward, 0->reverse)

    Positions are shifted for next-token prediction and reduced in fp32 (the wide tensors stay bf16
    upstream — same precision discipline as the off-policy loss)."""
    s = student_logits[:, :-1, :]
    t = teacher_logits[:, :-1, :]
    mask = gen_mask[:, 1:]
    if mask.sum() == 0:
        return student_logits.sum() * 0.0
    s_sel = s[mask].float()
    t_sel = t[mask].detach().float()

    log_p_s = F.log_softmax(s_sel / temperature, dim=-1)
    log_p_t = F.log_softmax(t_sel / temperature, dim=-1)

    if divergence == "forward_kl":        # KL(teacher || student)
        d = F.kl_div(log_p_s, log_p_t.exp(), reduction="batchmean")
    elif divergence == "reverse_kl":      # KL(student || teacher)
        d = F.kl_div(log_p_t, log_p_s.exp(), reduction="batchmean")
    else:                                 # generalized JSD(beta)
        p_s, p_t = log_p_s.exp(), log_p_t.exp()
        m = (jsd_beta * p_t + (1.0 - jsd_beta) * p_s).clamp_min(1e-9)
        log_m = m.log()
        d = (jsd_beta * F.kl_div(log_m, p_t, reduction="batchmean")
             + (1.0 - jsd_beta) * F.kl_div(log_m, p_s, reduction="batchmean"))
    return d * (temperature ** 2)


@torch.no_grad()
def validate(student, val_dl, device):
    """Mean hard-label CE on the completion span over the val set — the SAME metric stage 5 logs,
    so the on-policy val curve is directly comparable to the off-policy arms (it does not depend on
    rollouts). Returns None if there is no val data."""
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
# Rollout helpers
# --------------------------------------------------------------------------- #
def _set_use_cache(model, flag):
    """Best-effort toggle of use_cache through a (possibly PEFT-wrapped) model. generate() wants
    the KV cache on for speed; the training forward uses gradient checkpointing (cache off). Any
    failure is harmless — generation still works without the cache, just slower."""
    m = model
    for _ in range(4):
        cfg = getattr(m, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache"):
            try:
                cfg.use_cache = flag
            except Exception:
                pass
        m = getattr(m, "base_model", None) or getattr(m, "model", None)
        if m is None:
            break


@torch.no_grad()
def student_rollout(student, prompt_ids, tok, args, device):
    """Sample a completion from the CURRENT student policy for one prompt (batch size 1).

    Returns (full_ids [1, L], gen_mask [1, L]) where gen_mask is True on the generated tokens only
    (the prompt span is masked out, so the loss is on-policy — the student's own tokens)."""
    student.eval()                 # eval() => gradient-checkpointing's "cache incompatible" guard
    _set_use_cache(student, True)  # (gated on self.training) does NOT fire, so the KV cache is used
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    out = student.generate(
        input_ids=ids, attention_mask=attn,
        do_sample=args.gen_temperature > 0,
        temperature=max(args.gen_temperature, 1e-5),
        top_p=args.gen_top_p,
        max_new_tokens=args.gen_max_new_tokens,
        pad_token_id=tok.pad_token_id,
        use_cache=True,            # CRITICAL: pass it explicitly — gradient_checkpointing_enable()
                                   # left config.use_cache=False, and without the KV cache each
                                   # decoded token recomputes the whole context (O(L^2)), which is
                                   # the dominant cost of on-policy KD. Explicit kwarg wins over the
                                   # stale config value and restores normal autoregressive speed.
    )
    _set_use_cache(student, False)
    student.train()
    full = out[:, : args.max_seq_len]                 # [1, L]
    gen_mask = torch.zeros_like(full, dtype=torch.bool)
    n_prompt = len(prompt_ids)
    if full.shape[1] > n_prompt:
        gen_mask[:, n_prompt:] = True                 # only the sampled tokens carry loss
    return full, gen_mask


@torch.no_grad()
def student_rollout_batch(student, prompt_ids_list, tok, args, device):
    """Batched rollout: sample completions for ALL prompts in the micro-batch in ONE generate() call.

    The old path generated one sequence at a time (bs=1), leaving the GPU mostly idle (autoregressive
    decoding of a single 1.7B sequence is launch/memory-bound). Here the prompts are LEFT-padded for
    generation (so every row decodes from its own last prompt token), then each row is RE-PACKED as
    [prompt + its generated tokens up to and including its first EOS] and RIGHT-padded. With right
    padding + causal attention, every real token sees exactly the context it had in the bs=1 path, so
    the student/teacher forward and the loss are identical per row to the old code.

    Returns (full_ids [B, L], attn [B, L], gen_mask [B, L]); gen_mask is True only on each row's own
    generated tokens (prompt and padding excluded)."""
    pad = tok.pad_token_id
    gc = getattr(student, "generation_config", None)
    eos = getattr(gc, "eos_token_id", None) if gc is not None else None
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    eos_ids.discard(None)

    P = max(len(p) for p in prompt_ids_list)
    ids = torch.full((len(prompt_ids_list), P), pad, dtype=torch.long)
    am = torch.zeros_like(ids)
    for i, p in enumerate(prompt_ids_list):                      # left-pad for generation
        ids[i, P - len(p):] = torch.tensor(p, dtype=torch.long)
        am[i, P - len(p):] = 1
    student.eval()
    _set_use_cache(student, True)
    out = student.generate(
        input_ids=ids.to(device), attention_mask=am.to(device),
        do_sample=args.gen_temperature > 0, temperature=max(args.gen_temperature, 1e-5),
        top_p=args.gen_top_p, max_new_tokens=args.gen_max_new_tokens,
        pad_token_id=pad, use_cache=True, renormalize_logits=True,
    )
    _set_use_cache(student, False)
    student.train()

    rows, n_prompt = [], []
    for i, p in enumerate(prompt_ids_list):
        gen = out[i, P:].tolist()
        cut = next((j + 1 for j, t in enumerate(gen) if t in eos_ids), len(gen))   # keep first EOS
        seq = (list(p) + gen[:cut])[: args.max_seq_len]
        rows.append(seq); n_prompt.append(min(len(p), len(seq)))
    L = max(len(r) for r in rows)
    full = torch.full((len(rows), L), pad, dtype=torch.long)
    attn = torch.zeros_like(full)
    gen_mask = torch.zeros_like(full, dtype=torch.bool)
    for i, r in enumerate(rows):                                  # right-pad for the training forward
        full[i, :len(r)] = torch.tensor(r, dtype=torch.long)
        attn[i, :len(r)] = 1
        gen_mask[i, n_prompt[i]:len(r)] = True
    return full.to(device), attn.to(device), gen_mask.to(device)


# --------------------------------------------------------------------------- #
# Train
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Args: %s", vars(args))
    log.info("Device: %s | GPUs: %s", device, os.environ.get("SM_NUM_GPUS", "?"))

    # Optional MLflow tracking — fully guarded; any failure degrades to "no tracking", never
    # fails the (expensive co-resident) job.
    mlflow = None
    if args.mlflow_arn:
        try:
            import mlflow as _mlflow
            _mlflow.set_tracking_uri(args.mlflow_arn)
            _mlflow.set_experiment("onpolicy-kd")
            _mlflow.start_run(run_name=args.mlflow_run_name)
            _mlflow.log_params({
                "lambda_onpolicy": args.lambda_onpolicy, "divergence": args.divergence,
                "jsd_beta": args.jsd_beta, "student": args.student_model_id,
                "teacher": args.teacher_model_id, "kd_alpha": args.kd_alpha,
                "temperature": args.temperature, "gen_temperature": args.gen_temperature,
                "gen_top_p": args.gen_top_p, "gen_max_new_tokens": args.gen_max_new_tokens,
                "epochs": args.epochs, "lr": args.lr, "grad_accum": args.grad_accum,
                "per_device_batch_size": args.per_device_batch_size,
                "max_seq_len": args.max_seq_len, "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha, "use_lora": args.use_lora,
            })
            mlflow = _mlflow
            log.info("MLflow tracking enabled -> %s (experiment=onpolicy-kd, run=%s)",
                     args.mlflow_arn, args.mlflow_run_name)
        except Exception as e:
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

    # Teacher — co-resident, live. On-policy KD cannot precompute (sequences are the student's
    # own samples), so there is no offline source here, unlike stage 5.
    teacher = LiveTeacher(args.teacher_model_id, args.bf16)

    # Optim
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=args.lr)
    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(
        opt, int(total_steps * args.warmup_ratio), total_steps,
    )

    log.info("Train plan: rows=%d batch=%d grad_accum=%d -> %d opt steps/epoch, %d epochs, "
             "%d total | lr=%.2e lambda_onpolicy=%.2f divergence=%s T=%.1f gen_max_new=%d",
             len(ds), args.per_device_batch_size, args.grad_accum, steps_per_epoch,
             args.epochs, total_steps, args.lr, args.lambda_onpolicy, args.divergence,
             args.temperature, args.gen_max_new_tokens)
    LOG_EVERY = 10

    student.train()
    global_step = 0
    _nonfinite = 0          # count of skipped non-finite (NaN/Inf) steps — the divergence signal
    CHECKPOINT_EVERY = 50   # save the adapter every N optimizer steps so a late crash still leaves one
    rng = random.Random(args.seed)
    # Safety: save the adapter if SageMaker stops the job (MaxRuntime / manual stop sends SIGTERM,
    # then waits ~120s) so a late stop still leaves a usable adapter in /opt/ml/model.
    import signal
    def _save_adapter(tag):
        os.makedirs(args.model_dir, exist_ok=True)
        student.save_pretrained(args.model_dir); tok.save_pretrained(args.model_dir)
        log.info("saved adapter (%s) -> %s", tag, args.model_dir)
    def _on_sigterm(signum, frame):
        log.warning("SIGTERM received at global_step %d - saving adapter before exit", global_step)
        try: _save_adapter(f"sigterm@step{global_step}")
        finally: sys.exit(0)
    signal.signal(signal.SIGTERM, _on_sigterm)

    for epoch in range(args.epochs):
        opt.zero_grad()
        _epoch_loss_sum, _epoch_n, _n_on, _n_off = 0.0, 0, 0, 0
        for step, batch in enumerate(dl):
            # Pick the branch for this micro-step (GKD mixture).
            on_policy = rng.random() < args.lambda_onpolicy

            if on_policy:
                # 1) sample a completion from the current student (per-example, bs=1)
                # 1) BATCHED rollout for every prompt in the micro-batch (one generate() call)
                full_ids, attn, gen_mask = student_rollout_batch(
                    student, batch["prompt_ids"], tok, args, device)
                # 2) student + teacher forward over prompt+rollout (right-padded, causal)
                s_logits = student(input_ids=full_ids, attention_mask=attn).logits
                t_logits = teacher.logits(full_ids, attn).to(device)
                # 3) on-policy divergence on each row's OWN tokens, averaged PER ROW — identical to
                #    the old bs=1 path's mean over grad-accum micro-steps (no hard CE — no gold)
                _rl = [onpolicy_divergence(s_logits[i:i + 1], t_logits[i:i + 1], gen_mask[i:i + 1],
                                           args.temperature, args.divergence, args.jsd_beta)
                       for i in range(full_ids.shape[0])]
                loss = torch.stack(_rl).mean()
                parts = {"kd": float(loss.detach()), "ce": 0.0}
                _n_on += full_ids.shape[0]
            else:
                # Off-policy fallback == stage-5 live: teacher-text forward-KL + hard CE.
                input_ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                s_logits = student(input_ids=input_ids, attention_mask=attn).logits
                t_logits = teacher.logits(input_ids, attn).to(device)
                loss, parts = offpolicy_kd_loss(s_logits, t_logits, labels,
                                                args.temperature, args.kd_alpha)
                _n_off += 1

            # Robustness guard: a non-finite loss (pure on-policy reverse-KL at a large capacity gap
            # can blow up) must NOT backprop NaN into the weights — that corrupts the model and the
            # NEXT generate() dies with a CUDA multinomial assert. Skip the micro-step instead, so a
            # single bad batch can't kill a multi-hour run (the skip count flags a diverging run).
            if not torch.isfinite(loss):
                _nonfinite += 1
                log.warning("non-finite loss (%.4g) at epoch %d step %d — skipping micro-step "
                            "(total skipped: %d)", float(loss.detach()), epoch, step, _nonfinite)
                opt.zero_grad(set_to_none=True)
                continue
            (loss / args.grad_accum).backward()
            loss_val = float(loss.detach())   # detach before -> float (avoids the grad-tensor warning)
            _epoch_loss_sum += loss_val; _epoch_n += 1

            if (step + 1) % args.grad_accum == 0:
                _gnorm = torch.nn.utils.clip_grad_norm_(
                    [p for p in student.parameters() if p.requires_grad], 1.0)
                if not torch.isfinite(_gnorm):
                    _nonfinite += 1
                    log.warning("non-finite grad norm at epoch %d step %d — skipping optimizer step "
                                "(total skipped: %d)", epoch, step, _nonfinite)
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.step()
                sched.step()
                opt.zero_grad()
                global_step += 1
                if CHECKPOINT_EVERY and global_step % CHECKPOINT_EVERY == 0:
                    _save_adapter(f"step {global_step}")
                if global_step == 1 or global_step % LOG_EVERY == 0:
                    log.info("epoch %d step %d/%d loss %.4f (%s) lr %.2e [on %d / off %d]",
                             epoch, global_step, total_steps, loss_val,
                             "on-policy" if on_policy else "off-policy",
                             sched.get_last_lr()[0], _n_on, _n_off)
                    if mlflow is not None:
                        try:
                            mlflow.log_metrics({
                                "loss": loss_val, "kd": parts["kd"], "ce": parts["ce"],
                                "lr": sched.get_last_lr()[0], "epoch": epoch,
                                "frac_on_policy": _n_on / max(_n_on + _n_off, 1),
                            }, step=global_step)
                        except Exception:
                            pass

        _epoch_mean = _epoch_loss_sum / max(_epoch_n, 1)
        log.info("epoch %d complete: mean loss %.4f over %d micro-steps (on %d / off %d) | "
                 "%d non-finite steps skipped so far", epoch, _epoch_mean, _epoch_n, _n_on, _n_off,
                 _nonfinite)
        _val = validate(student, val_dl, device)
        if _val is not None:
            log.info("epoch %d validation: val_loss %.4f", epoch, _val)
        _save_adapter(f"end of epoch {epoch}")   # a mid-run stop still leaves the last full epoch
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
