#!/usr/bin/env python
"""
Step 1 job — fine-tune the released decision model; upload the trained (uncalibrated)
checkpoint to S3.

Launched by src/train.sh as a SINGLE process: this wrapper resolves inputs and then
shells out to `python -m training.train` (wrapping it in torchrun for multi-GPU itself),
so the Strands package owns the training loop and DDP.

Inputs:  --data-s3 (from step 0) + --init-from (Hub id or S3 checkpoint)
Outputs: --output-model-s3  (trained checkpoint, raw files)
"""
from __future__ import annotations

import argparse
import os

import _shared
import common
from phases import train


def main():
    log = common.setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    _shared.add_pipeline_args(p)
    p.add_argument("--data-s3", required=True, help="s3://.../data (from step 0)")
    p.add_argument("--output-model-s3", required=True, help="s3://.../model")
    args = p.parse_args()

    if not args.output_model_s3.startswith("s3://"):
        raise SystemExit(f"--output-model-s3 must be an s3:// URI, got {args.output_model_s3!r}")

    common.assert_gpu_ready()
    common.resolve_hf_token()
    cfg = _shared.cfg_from_args(args)
    paths = common.local_paths()

    common.s3_download_prefix(args.data_s3, paths["data"])

    # Resolve the init_from checkpoint: localise it if it is an S3 URI.
    init_from = common.resolve_checkpoint_input(
        cfg["init_from"], os.path.join(paths["work"], "init_from"))

    log.info("STEP 1 (train): init_from=%s -> %s", init_from, args.output_model_s3)
    train.run(cfg, paths, init_from)

    common.s3_upload_dir(paths["model"], args.output_model_s3)
    log.info("STEP 1 done. Trained checkpoint at %s", args.output_model_s3)


if __name__ == "__main__":
    main()
