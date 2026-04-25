#!/usr/bin/env bash
# Local multi-GPU DDP training via accelerate launch
# Usage: bash launch/local_ddp.sh [num_gpus] [extra hydra overrides...]

set -e
NUM_GPUS=${1:-2}
shift || true

cd "$(dirname "$0")/.."

accelerate launch \
  --num_processes "${NUM_GPUS}" \
  --mixed_precision bf16 \
  scripts/train.py \
  trainer=ddp \
  "$@"
