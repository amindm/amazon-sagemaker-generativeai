#!/bin/bash
#
# Step 1 entrypoint — fine-tune the decision model.
#
# This runs train_job.py as a SINGLE process. train_job.py resolves inputs and then
# invokes `python -m training.train` itself, wrapping it in torchrun for multi-GPU — so
# the Strands package owns DDP and we don't double-launch it here.
#
# Config arrives as ENVIRONMENT VARIABLES set by the launcher's environment={...}.
#
set -euo pipefail

echo "=================================================================="
echo " STEP 1 — FINE-TUNE"
echo "=================================================================="

: "${DATA_S3:?DATA_S3 not set}"
: "${OUTPUT_MODEL_S3:?OUTPUT_MODEL_S3 not set}"

INIT_FROM="${INIT_FROM:-StrandsAgents/strands-decider-E2B-gemma4-v1-2610}"
EPOCHS="${EPOCHS:-1}"
LR="${LR:-1e-4}"
HEAD_LR="${HEAD_LR:-2e-4}"
KL_FROZEN_WEIGHT="${KL_FROZEN_WEIGHT:-0.3}"
REPLAY_RECORDS="${REPLAY_RECORDS:-2000}"
GROUP_BY_LENGTH="${GROUP_BY_LENGTH:-1}"
MICRO_BATCH="${MICRO_BATCH:-8}"
MAX_LENGTH="${MAX_LENGTH:-0}"
TRAIN_GPUS="${TRAIN_GPUS:-1}"
SEED="${SEED:-42}"

cd "$(dirname "$0")"
echo "init_from  : ${INIT_FROM}"
echo "data       : ${DATA_S3}"
echo "epochs/lr  : ${EPOCHS} / ${LR}  (head_lr=${HEAD_LR})"
echo "train gpus : ${TRAIN_GPUS} (1 = single-GPU; 0 = all visible)"
echo "kl anchor  : ${KL_FROZEN_WEIGHT}   replay=${REPLAY_RECORDS}"
echo "output     : ${OUTPUT_MODEL_S3}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

python train_job.py \
  --init-from         "${INIT_FROM}" \
  --data-s3           "${DATA_S3}" \
  --epochs            "${EPOCHS}" \
  --lr                "${LR}" \
  --head-lr           "${HEAD_LR}" \
  --kl-frozen-weight  "${KL_FROZEN_WEIGHT}" \
  --replay-records    "${REPLAY_RECORDS}" \
  --group-by-length   "${GROUP_BY_LENGTH}" \
  --micro-batch       "${MICRO_BATCH}" \
  --max-length        "${MAX_LENGTH}" \
  --train-gpus        "${TRAIN_GPUS}" \
  --seed              "${SEED}" \
  --output-model-s3   "${OUTPUT_MODEL_S3}"

echo "STEP 1 complete."
