"""Shared argument parsing + cfg builder for the per-step job entry scripts.

Each step (prepare_job, train_job, calibrate_job, evaluate_job) reuses these so the
phase `cfg` dict always has every key the phases read, regardless of which step runs.
"""
from __future__ import annotations

import argparse


def add_pipeline_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    # --- what to fine-tune ---
    p.add_argument("--init-from", default="StrandsAgents/strands-decider-E2B-gemma4-v1-2610",
                   help="released Strands Decider checkpoint (Hub id or S3 URI). The torso, "
                        "LoRA rank and head size are read from its strands_decider_config.json.")

    # --- workload / data ---
    p.add_argument("--workload", default="workload.json",
                   help="routing-taxonomy spec (questions + option criteria + labelling rules)")
    p.add_argument("--data-source", default="synthetic",
                   choices=["synthetic", "provided", "prebuilt"],
                   help="synthetic: generate from the spec; provided: one labelled jsonl to "
                        "split; prebuilt: train/calibration/development already built (by the "
                        "standalone datagen tool) — used as-is, no regeneration or re-split.")
    p.add_argument("--provided-data-s3", default="",
                   help="s3://.../rows.jsonl when --data-source provided (else empty)")
    p.add_argument("--dataset-s3", default="",
                   help="s3://.../prefix holding train/calibration/development.jsonl + "
                        "workload.json when --data-source prebuilt")
    p.add_argument("--gen-endpoint", default="",
                   help="OpenAI-compatible base URL for synthetic generation (optional). "
                        "If empty, prepare uses the bundled template rows for the example workload.")
    p.add_argument("--gen-model", default="gpt-4.1-mini")
    p.add_argument("--n-records", type=int, default=1200, help="total labelled records to build")
    p.add_argument("--seed", type=int, default=42)

    # --- fine-tune (Strands `init_from` route) ---
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-4, help="torso + adapter learning rate")
    p.add_argument("--head-lr", type=float, default=2e-4,
                   help="readout-head LR (default 1e-3 is for a RANDOM head; the released head "
                        "is already trained, so we lower it)")
    p.add_argument("--kl-frozen-weight", type=float, default=0.3,
                   help="weight of the KL anchor to the released model (0 disables)")
    p.add_argument("--replay-records", type=int, default=2000,
                   help="public replay rows mixed into training to limit forgetting (0 disables)")
    p.add_argument("--group-by-length", type=int, default=1, choices=[0, 1])
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--max-length", type=int, default=0,
                   help="0 = inherit the checkpoint's max_length")
    p.add_argument("--train-gpus", type=int, default=1,
                   help="GPUs for training. 1 (default) = single-GPU, which is plenty for a "
                        "2B/E2B fine-tune and avoids the multi-GPU DDP path entirely. "
                        "0 = use all visible GPUs (torchrun) — only worth it for a large corpus.")

    # --- eval ---
    p.add_argument("--eval-base", type=int, default=1, choices=[0, 1],
                   help="also evaluate the released model (the baseline)")
    p.add_argument("--recalibrate-base", type=int, default=1, choices=[0, 1],
                   help="recalibrate the released baseline on the SAME calibration slice "
                        "before serving it (fair apples-to-apples). 0 = serve as shipped.")
    p.add_argument("--error-budget", type=float, default=0.05,
                   help="target error rate for the coverage@error business metric")
    p.add_argument("--posthoc-calibration", default="none",
                   choices=["none", "isotonic", "platt"],
                   help="fit an extra confidence calibrator on the calibration set and report a "
                        "'<model> + <method>' variant — can fix non-uniform miscalibration that "
                        "temperature scaling cannot")
    return p


def cfg_from_args(args) -> dict:
    return {
        "init_from": args.init_from,
        "workload": args.workload,
        "data_source": args.data_source,
        "provided_data_s3": args.provided_data_s3,
        "dataset_s3": args.dataset_s3,
        "gen_endpoint": args.gen_endpoint,
        "gen_model": args.gen_model,
        "n_records": args.n_records,
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "head_lr": args.head_lr,
        "kl_frozen_weight": args.kl_frozen_weight,
        "replay_records": args.replay_records,
        "group_by_length": bool(args.group_by_length),
        "micro_batch": args.micro_batch,
        "max_length": args.max_length,
        "train_gpus": args.train_gpus,
        "eval_base": bool(args.eval_base),
        "recalibrate_base": bool(args.recalibrate_base),
        "error_budget": args.error_budget,
        "posthoc_calibration": args.posthoc_calibration,
    }
