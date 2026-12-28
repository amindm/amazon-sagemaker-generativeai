#!/usr/bin/env python
"""
Step 0 job — prepare data, upload the JSONL splits to S3.

Inputs:  workload spec (bundled or provided) + optional provided rows / gen endpoint
Outputs: --output-data-s3   (train/calibration/development[/replay] .jsonl + workload.json)

CPU-only; runs fine on a small instance or locally.
"""
from __future__ import annotations

import argparse
import os

import _shared
import common
from phases import prepare


def main():
    log = common.setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    _shared.add_pipeline_args(p)
    p.add_argument("--output-data-s3", required=True, help="s3://.../data")
    args = p.parse_args()

    if not args.output_data_s3.startswith("s3://"):
        raise SystemExit(f"--output-data-s3 must be an s3:// URI, got {args.output_data_s3!r}")

    common.resolve_hf_token()
    cfg = _shared.cfg_from_args(args)
    paths = common.local_paths()

    # Pull provided rows if requested.
    if cfg["data_source"] == "provided" and cfg["provided_data_s3"]:
        common.s3_download_file(cfg["provided_data_s3"],
                                os.path.join(paths["data"], "_provided.jsonl"))
    # Pull a prebuilt dataset (train/calibration/development/workload.json) if requested.
    if cfg["data_source"] == "prebuilt":
        if not cfg["dataset_s3"]:
            raise SystemExit("data-source=prebuilt requires --dataset-s3")
        common.s3_download_prefix(cfg["dataset_s3"], paths["data"])

    log.info("STEP 0 (prepare): workload=%s -> %s", cfg["workload"], args.output_data_s3)
    prepare.run(cfg, paths)
    common.s3_upload_dir(paths["data"], args.output_data_s3)
    log.info("STEP 0 done. Data at %s", args.output_data_s3)


if __name__ == "__main__":
    main()
