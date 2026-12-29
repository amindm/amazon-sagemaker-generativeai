#!/usr/bin/env python
"""Offline (precompute) — teacher top-k logit precompute.

Runs the 32B Qwen3 teacher ONCE over the training set and stores, for every
completion token, the teacher's top-k next-token logits. The student training
job (train.py --logit-source precomputed) then trains on these stored soft
targets on a small instance, and can be re-run many times (epochs, LR sweeps,
different student sizes) without ever touching the teacher again.

This is itself a ModelTrainer job (custom container, needs the big teacher box),
OR can be run locally on a suitable GPU host. Output layout (consumed by
PrecomputedTeacher in train.py):

  <out>/topk_indices.pt  LongTensor  [N_rows, T_max, k]  (padded with 0)
  <out>/topk_values.pt   FloatTensor [N_rows, T_max, k]  (padded with -1e4)
  <out>/meta.json        {"top_k","vocab_size","rows","t_max"}

Row ordering is the train.jsonl line order — train.py aligns by that same index.

Tokenization MUST match train.py exactly (same tokenizer, same chat template,
same max_seq_len), otherwise stored logits won't line up with student positions.
Teacher and student share the Qwen3 tokenizer/vocab (verified: vocab 151643),
which is what makes logit distillation valid for this pair.
"""

import argparse
import json
import os
import sys
import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kd_models as KM   # model-family plumbing; MUST match train.py's tokenization exactly

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    stream=sys.stdout)
log = logging.getLogger("precompute")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-model-id", default="Qwen/Qwen3-32B")
    p.add_argument("--tokenizer-id", default="Qwen/Qwen3-1.7B",
                   help="Use the student tokenizer to guarantee alignment; "
                        "identical to the teacher's for this Qwen3 pair.")
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--max-train-rows", type=int, default=0,
                   help="Train on the FIRST N rows of train.jsonl (0 = all). Precompute uses the same "
                        "first-N slice, so stored teacher logits stay index-aligned.")
    p.add_argument("--bf16", type=int, default=1)
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    p.add_argument("--out-dir", default=os.environ.get("SM_MODEL_DIR", "teacher_logits"))
    return p.parse_args()


IGNORE_INDEX = -100


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Args: %s", vars(args))

    tok = AutoTokenizer.from_pretrained(args.tokenizer_id, trust_remote_code=True)
    KM.make_deterministic(tok, args.tokenizer_id)   # same pinned template as train.py
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    log.info("Loading teacher %s (sharded)", args.teacher_model_id)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_model_id, device_map="auto",
        **KM.load_kwargs(args.teacher_model_id, torch.bfloat16 if args.bf16 else torch.float16))
    teacher.eval()

    rows = []
    with open(os.path.join(args.train_dir, "train.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.max_train_rows and args.max_train_rows < len(rows):
        rows = rows[: args.max_train_rows]   # SAME first-N slice as train.py -> index-aligned
    log.info("Rows: %d", len(rows))

    N, k, T = len(rows), args.top_k, args.max_seq_len
    vocab = teacher.config.vocab_size
    # Allocate on CPU; these can be large — dtype kept compact.
    all_idx = torch.zeros((N, T, k), dtype=torch.long)
    all_val = torch.full((N, T, k), -1e4, dtype=torch.float16)

    for i, rec in enumerate(rows):
        msgs = rec["messages"]
        ids = KM.apply_template(tok, msgs, model_id=args.tokenizer_id, add_generation_prompt=False)
        ids = ids[:T]
        input_ids = torch.tensor([ids], device=device)
        with torch.no_grad():
            out = teacher(input_ids=input_ids)
        logits = out.logits[0].float()                       # [t, V]
        topv, topi = torch.topk(logits, k, dim=-1)           # [t, k]
        t = logits.shape[0]
        all_idx[i, :t] = topi.cpu()
        all_val[i, :t] = topv.half().cpu()
        if (i + 1) % 50 == 0:
            log.info("precomputed %d/%d", i + 1, N)

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save(all_idx, os.path.join(args.out_dir, "topk_indices.pt"))
    torch.save(all_val, os.path.join(args.out_dir, "topk_values.pt"))
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({"top_k": k, "vocab_size": vocab, "rows": N, "t_max": T}, f)
    log.info("Wrote top-k logits for %d rows to %s", N, args.out_dir)
    # NOTE: the launching job sets OutputDataConfig CompressionType=NONE so these
    # land as LOOSE files in S3 (not model.tar.gz), which the B sweep's
    # teacher_logits channel reads directly.


if __name__ == "__main__":
    main()
