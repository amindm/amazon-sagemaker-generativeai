#!/bin/bash
#
# Step 2 entrypoint — calibrate the trained checkpoint (CPU/GPU; single process).
# Config arrives as ENVIRONMENT VARIABLES set by the launcher's environment={...}.
#
set -euo pipefail

echo "=================================================================="
echo " STEP 2 — CALIBRATE"
echo "=================================================================="

: "${DATA_S3:?DATA_S3 not set}"
: "${MODEL_S3:?MODEL_S3 not set}"
: "${OUTPUT_CALIBRATED_S3:?OUTPUT_CALIBRATED_S3 not set}"

cd "$(dirname "$0")"
echo "model      : ${MODEL_S3}"
echo "data       : ${DATA_S3}"
echo "output     : ${OUTPUT_CALIBRATED_S3}"

python calibrate_job.py \
  --data-s3               "${DATA_S3}" \
  --model-s3              "${MODEL_S3}" \
  --output-calibrated-s3  "${OUTPUT_CALIBRATED_S3}"

echo "STEP 2 complete."
