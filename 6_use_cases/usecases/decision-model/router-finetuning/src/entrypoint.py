#!/usr/bin/env python
"""
Combined entrypoint — run the WHOLE pipeline (prepare -> train -> calibrate -> evaluate)
inside ONE SageMaker training job on a single instance.

Used by ../launch_job.py. It shells out to the same step wrappers the per-step notebooks
use (prepare.sh / train.sh / calibrate.sh / evaluate.sh), so each step has a single source
of truth. Artifacts move between steps through S3 under one --output-s3 prefix.

For the per-step pipeline (each phase its own right-sized job), use the notebooks in
../notebooks/ instead.

Hyperparameters arrive from ModelTrainer as --key value CLI args.
"""
from __future__ import annotations

import argparse
import os

import _shared
import common


def _args_to_env(args) -> dict:
    return {
        "INIT_FROM": args.init_from,
        "WORKLOAD": args.workload,
        "DATA_SOURCE": args.data_source,
        "PROVIDED_DATA_S3": args.provided_data_s3 or "",
        "DATASET_S3": args.dataset_s3 or "",
        "GEN_ENDPOINT": args.gen_endpoint or "",
        "GEN_MODEL": args.gen_model,
        "N_RECORDS": str(args.n_records),
        "SEED": str(args.seed),
        "EPOCHS": str(args.epochs),
        "LR": str(args.lr),
        "HEAD_LR": str(args.head_lr),
        "KL_FROZEN_WEIGHT": str(args.kl_frozen_weight),
        "REPLAY_RECORDS": str(args.replay_records),
        "GROUP_BY_LENGTH": str(args.group_by_length),
        "MICRO_BATCH": str(args.micro_batch),
        "MAX_LENGTH": str(args.max_length),
        "TRAIN_GPUS": str(args.train_gpus),
        "EVAL_BASE": str(args.eval_base),
        "RECALIBRATE_BASE": str(args.recalibrate_base),
        "ERROR_BUDGET": str(args.error_budget),
        "POSTHOC_CALIBRATION": args.posthoc_calibration,
    }


def main():
    log = common.setup_logging()
    p = argparse.ArgumentParser(description=__doc__)
    _shared.add_pipeline_args(p)
    p.add_argument("--output-s3", required=True,
                   help="s3://.../run_xyz base prefix; substeps write data/, model/, "
                        "calibrated_model/, results/ underneath it")
    p.add_argument("--skip-eval", type=int, default=0, choices=[0, 1])
    p.add_argument("--skip-train", type=int, default=0, choices=[0, 1],
                   help="reuse existing model/ under --output-s3 (eval-only / re-eval runs)")
    p.add_argument("--skip-calibrate", type=int, default=0, choices=[0, 1],
                   help="reuse existing calibrated_model/ under --output-s3")
    args = p.parse_args()

    if not args.output_s3.startswith("s3://"):
        raise SystemExit(f"--output-s3 must be an s3:// URI, got {args.output_s3!r}")

    base = args.output_s3.rstrip("/")
    data_s3 = f"{base}/data"
    model_s3 = f"{base}/model"
    calibrated_s3 = f"{base}/calibrated_model"
    results_s3 = f"{base}/results"

    here = os.path.dirname(os.path.abspath(__file__))
    env = {**os.environ, **_args_to_env(args)}

    def step(script, extra):
        common.run(["bash", os.path.join(here, script)], env={**env, **extra})

    log.info("PIPELINE start -> %s", base)
    step("prepare.sh", {"OUTPUT_DATA_S3": data_s3})
    if args.skip_train:
        log.info("skip-train: reusing existing model at %s", model_s3)
    else:
        step("train.sh", {"DATA_S3": data_s3, "OUTPUT_MODEL_S3": model_s3})
    if args.skip_calibrate:
        log.info("skip-calibrate: reusing existing calibrated model at %s", calibrated_s3)
    else:
        step("calibrate.sh", {"DATA_S3": data_s3, "MODEL_S3": model_s3,
                              "OUTPUT_CALIBRATED_S3": calibrated_s3})
    if not args.skip_eval:
        step("evaluate.sh", {"DATA_S3": data_s3, "CALIBRATED_S3": calibrated_s3,
                             "OUTPUT_RESULTS_S3": results_s3})
    log.info("PIPELINE done. Artifacts under %s", base)


if __name__ == "__main__":
    main()
