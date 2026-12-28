#!/bin/bash
#
# Step 0 entrypoint — prepare data (CPU, no torchrun).
# Config arrives as ENVIRONMENT VARIABLES set by the launcher's environment={...}.
#
set -euo pipefail

echo "=================================================================="
echo " STEP 0 — PREPARE DATA"
echo "=================================================================="

: "${OUTPUT_DATA_S3:?OUTPUT_DATA_S3 not set}"

WORKLOAD="${WORKLOAD:-workload.json}"
DATA_SOURCE="${DATA_SOURCE:-synthetic}"
PROVIDED_DATA_S3="${PROVIDED_DATA_S3:-}"
DATASET_S3="${DATASET_S3:-}"
GEN_ENDPOINT="${GEN_ENDPOINT:-}"
GEN_MODEL="${GEN_MODEL:-gpt-4.1-mini}"
N_RECORDS="${N_RECORDS:-1200}"
SEED="${SEED:-42}"

cd "$(dirname "$0")"
echo "workload   : ${WORKLOAD}"
echo "source     : ${DATA_SOURCE}"
echo "n_records  : ${N_RECORDS}"
echo "output     : ${OUTPUT_DATA_S3}"

python prepare_job.py \
  --workload          "${WORKLOAD}" \
  --data-source       "${DATA_SOURCE}" \
  --provided-data-s3  "${PROVIDED_DATA_S3}" \
  --dataset-s3        "${DATASET_S3}" \
  --gen-endpoint      "${GEN_ENDPOINT}" \
  --gen-model         "${GEN_MODEL}" \
  --n-records         "${N_RECORDS}" \
  --seed              "${SEED}" \
  --output-data-s3    "${OUTPUT_DATA_S3}"

echo "STEP 0 complete."
