#!/usr/bin/env bash
# Multi-GPU via torchrun (PyTorch native)
# Usage: bash launch/torchrun.sh [num_gpus] [extra hydra overrides...]

set -e
NUM_GPUS=${1:-2}
shift || true

cd "$(dirname "$0")/.."

torchrun \
  --nproc_per_node "${NUM_GPUS}" \
  --master_port 29500 \
  scripts/train.py \
  trainer=ddp \
  "$@"
