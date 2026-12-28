#!/usr/bin/env python
"""
Step 3 job — evaluate released (zero-shot) vs fine-tuned (calibrated); upload metrics +
charts to S3.

Inputs:  --data-s3 (development.jsonl) + --calibrated-s3 (from step 2) + --init-from
Outputs: --output-results-s3  (metrics.json/csv, reliability.png, comparison.png, samples)
"""
from __future__ import annotations

import argparse
import os
import shutil

import _shared
import common
from phases import calibrate as calibrate_phase
from phases import evaluate


def main():
    log = common.setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    _shared.add_pipeline_args(p)
    p.add_argument("--data-s3", required=True, help="s3://.../data (from step 0)")
    p.add_argument("--calibrated-s3", required=True, help="s3://.../calibrated_model (step 2)")
    p.add_argument("--output-results-s3", required=True, help="s3://.../results")
    args = p.parse_args()

    common.assert_gpu_ready()
    common.resolve_hf_token()
    # Install the Strands package so `strands-decider serve` is on PATH for inference,
    # and so `training.evaluate calibrate` is importable for the baseline recalibration.
    repo = common.ensure_strands_repo()
    cfg = _shared.cfg_from_args(args)
    paths = common.local_paths()

    common.s3_download_prefix(args.data_s3, paths["data"])
    common.s3_download_prefix(args.calibrated_s3, paths["calibrated_model"])

    specs = [("fine-tuned", paths["calibrated_model"])]
    if cfg["eval_base"]:
        label, path = _prepare_baseline(cfg, paths, repo,
                                        recalibrate=cfg["recalibrate_base"])
        specs.insert(0, (label, path))

    log.info("STEP 3 (evaluate): %d models -> %s", len(specs), args.output_results_s3)
    evaluate.run(cfg, paths, specs)

    common.s3_upload_dir(paths["results"], args.output_results_s3)
    log.info("STEP 3 done. Results at %s", args.output_results_s3)


def _prepare_baseline(cfg, paths, repo, recalibrate: bool = True):
    """Return (label, path) for the released-model baseline.

    By default we download the released checkpoint to a writable dir and recalibrate it
    on the SAME calibration slice the fine-tune used. That makes "baseline" the fair
    best-you-can-do-without-fine-tuning number: the released model's own carried
    temperature was fitted on public data, so refitting it on the user's calibration
    slice is the honest zero-shot comparison. Set recalibrate=False to serve it as-is.
    """
    local = common.ensure_local_checkpoint(
        cfg["init_from"], os.path.join(paths["work"], "baseline"))
    if not recalibrate:
        return ("released (as shipped)", local)

    import decider_data as D
    calib_file = D.convert_file_to_training(
        os.path.join(paths["data"], "calibration.jsonl"))
    dst = os.path.join(paths["work"], "baseline_recalibrated")
    if os.path.abspath(local) != os.path.abspath(dst):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(local, dst)
    calibrate_phase.calibrate_in_place(repo, dst, calib_file)
    return ("released (recalibrated)", dst)


if __name__ == "__main__":
    main()
