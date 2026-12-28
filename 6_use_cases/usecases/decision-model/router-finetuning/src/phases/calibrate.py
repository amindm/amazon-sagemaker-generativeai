"""
Phase 2 — Calibrate the fine-tuned checkpoint.

An init_from run resets temperatures to 1 (the release is a soup), so the fine-tuned
model's confidence is meaningless until we fit a temperature per primitive on a held-out
slice. We copy the trained checkpoint to paths['calibrated_model'] and run the Strands
calibrator on it against calibration.jsonl (disjoint from development, which eval uses).

    python -m training.evaluate calibrate <checkpoint> --data <calibration rows>

Calibration (and the confidence thresholds that follow from it) is per checkpoint — it
must be re-read after every retrain.
"""
from __future__ import annotations

import logging
import os
import shutil

import common
import decider_data as D

LOG = logging.getLogger("decider-job.calibrate")


def run(cfg, paths) -> str:
    src = paths["model"]
    dst = paths["calibrated_model"]
    serve_calib = os.path.join(paths["data"], "calibration.jsonl")
    if not os.path.exists(serve_calib):
        raise SystemExit(f"missing {serve_calib}; run prepare first.")
    # Convert serve-format -> trainer Example format for the calibrator.
    calib_file = D.convert_file_to_training(serve_calib)

    # Work on a copy so the uncalibrated checkpoint stays intact for inspection.
    if os.path.abspath(src) != os.path.abspath(dst):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        LOG.info("copied trained checkpoint %s -> %s for calibration", src, dst)

    # `training.evaluate` is importable only from a clone of the Strands repo.
    repo = common.ensure_strands_repo()
    calibrate_in_place(repo, dst, calib_file)
    LOG.info("calibrate done -> %s", dst)
    return dst


def calibrate_in_place(repo: str, ckpt_dir: str, calib_file: str) -> str:
    """Fit a temperature per primitive on calib_file and write it INTO ckpt_dir.
    Reusable by the evaluator to fairly recalibrate the released baseline."""
    common.run(["python", "-m", "training.evaluate", "calibrate", ckpt_dir,
                "--data", calib_file], cwd=repo)
    return ckpt_dir
