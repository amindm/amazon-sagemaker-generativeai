"""
Phase 1 — Fine-tune the released decision model on the custom taxonomy.

This phase does NOT reimplement the decider training loop — the Strands package owns it.
We:
  1. resolve the `init_from` checkpoint (Hub id, or download an S3 copy),
  2. emit the fine-tune YAML (finetune_config, `init_from` route),
  3. invoke `python -m training.train --config <yaml>` (under torchrun on multi-GPU),
     which warm-starts the released LoRA adapter + readout head and trains both toward
     your rows, anchored to the released model by a frozen-KL term.

The result in paths['model'] is an UNCALIBRATED checkpoint — temperatures are reset to 1
on an init_from run (the release is a soup), so phase 2 (calibrate) must run before eval
or serving.
"""
from __future__ import annotations

import logging
import os

import common
import decider_data as D
import finetune_config

LOG = logging.getLogger("decider-job.train")


def run(cfg, paths, init_from_resolved: str) -> str:
    serve_train = os.path.join(paths["data"], "train.jsonl")
    if not os.path.exists(serve_train):
        raise SystemExit(f"missing {serve_train}; run prepare first.")

    # The Strands trainer reads the flat one-triple-per-line Example format, not our
    # serve format, so convert just-in-time to sibling *.examples.jsonl files.
    train_file = D.convert_file_to_training(serve_train)
    serve_replay = os.path.join(paths["data"], "replay.jsonl")
    replay = D.convert_file_to_training(serve_replay) if os.path.exists(serve_replay) else None

    out = paths["model"]
    # init_from may have been localised from S3; thread the resolved value through.
    run_cfg = {**cfg, "init_from": init_from_resolved}
    yaml_text = finetune_config.build_finetune_yaml(run_cfg, train_file, out, replay_file=replay)
    cfg_path = os.path.join(paths["work"], "finetune.yaml")
    with open(cfg_path, "w") as f:
        f.write(yaml_text)
    LOG.info("wrote fine-tune config -> %s", cfg_path)

    # `training.train` is importable only from a clone of the Strands repo, so run it
    # with cwd = the repo root. All paths we pass (config, train_files, output_dir) are
    # absolute, so the working directory does not affect them.
    repo = common.ensure_strands_repo()

    # How many GPUs to train on. Default 1: a 2B/E2B fine-tune on a few hundred-thousand
    # rows is compute-bound on one GPU (~6-10 GiB peak per the Strands hardware notes), so
    # single-GPU is both sufficient and far more robust — the multi-GPU torchrun/DDP path
    # is where the Gemma torso segfaults. Set train_gpus=0 to use all GPUs for a large run.
    visible = common.num_gpus()
    want = cfg.get("train_gpus", 1)
    use = visible if want == 0 else min(want, visible or 1)

    env = {}
    if use <= 1:
        cmd = ["python", "-m", "training.train", "--config", cfg_path]
        # Pin to a single device even on a multi-GPU box so the loop stays single-process.
        if visible > 1:
            env["CUDA_VISIBLE_DEVICES"] = "0"
        LOG.info("launching Strands training on a single GPU (cwd=%s, %d visible)", repo, visible)
    else:
        cmd = ["torchrun", "--standalone", "--nnodes", "1", "--nproc_per_node", str(use),
               "-m", "training.train", "--config", cfg_path]
        LOG.info("launching Strands training under torchrun on %d GPUs (cwd=%s)", use, repo)

    common.run(cmd, cwd=repo, env=env or None)

    if not os.listdir(out):
        raise RuntimeError(f"training produced no files in {out}; check the Strands logs above.")
    LOG.info("fine-tune done (UNCALIBRATED) -> %s", out)
    return out
