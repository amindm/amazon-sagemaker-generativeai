#!/usr/bin/env python
"""
Step 2 job — calibrate the trained checkpoint; upload the calibrated checkpoint to S3.

Inputs:  --data-s3 (calibration.jsonl) + --model-s3 (from step 1)
Outputs: --output-calibrated-s3  (calibrated checkpoint, raw files)
"""
from __future__ import annotations

import argparse
import os

import _shared
import common
from phases import calibrate


def main():
    log = common.setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    _shared.add_pipeline_args(p)
    p.add_argument("--data-s3", required=True, help="s3://.../data (from step 0)")
    p.add_argument("--model-s3", required=True, help="s3://.../model (from step 1)")
    p.add_argument("--output-calibrated-s3", required=True, help="s3://.../calibrated_model")
    args = p.parse_args()

    common.assert_gpu_ready()
    common.resolve_hf_token()
    cfg = _shared.cfg_from_args(args)
    paths = common.local_paths()

    common.s3_download_prefix(args.data_s3, paths["data"])
    common.s3_download_prefix(args.model_s3, paths["model"])

    log.info("STEP 2 (calibrate): %s", args.model_s3)
    calibrate.run(cfg, paths)

    common.s3_upload_dir(paths["calibrated_model"], args.output_calibrated_s3)
    log.info("STEP 2 done. Calibrated checkpoint at %s", args.output_calibrated_s3)


if __name__ == "__main__":
    main()
