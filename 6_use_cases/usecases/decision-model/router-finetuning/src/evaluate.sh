#!/bin/bash
#
# Step 3 entrypoint — evaluate released (zero-shot) vs fine-tuned (calibrated).
# Config arrives as ENVIRONMENT VARIABLES set by the launcher's environment={...}.
#
set -euo pipefail

echo "=================================================================="
echo " STEP 3 — EVALUATE"
echo "=================================================================="

: "${DATA_S3:?DATA_S3 not set}"
: "${CALIBRATED_S3:?CALIBRATED_S3 not set}"
: "${OUTPUT_RESULTS_S3:?OUTPUT_RESULTS_S3 not set}"

INIT_FROM="${INIT_FROM:-StrandsAgents/strands-decider-E2B-gemma4-v1-2610}"
EVAL_BASE="${EVAL_BASE:-1}"
RECALIBRATE_BASE="${RECALIBRATE_BASE:-1}"
ERROR_BUDGET="${ERROR_BUDGET:-0.05}"
POSTHOC_CALIBRATION="${POSTHOC_CALIBRATION:-none}"

cd "$(dirname "$0")"
echo "calibrated : ${CALIBRATED_S3}"
echo "baseline   : ${INIT_FROM} (eval_base=${EVAL_BASE} recalibrate=${RECALIBRATE_BASE})"
echo "output     : ${OUTPUT_RESULTS_S3}"

python evaluate_job.py \
  --init-from          "${INIT_FROM}" \
  --data-s3            "${DATA_S3}" \
  --calibrated-s3      "${CALIBRATED_S3}" \
  --eval-base          "${EVAL_BASE}" \
  --recalibrate-base   "${RECALIBRATE_BASE}" \
  --error-budget       "${ERROR_BUDGET}" \
  --posthoc-calibration "${POSTHOC_CALIBRATION}" \
  --output-results-s3  "${OUTPUT_RESULTS_S3}"

echo "STEP 3 complete."
