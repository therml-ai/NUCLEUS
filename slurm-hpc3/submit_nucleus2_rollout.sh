#!/bin/bash
#SBATCH -A amowli_lab_gpu
#SBATCH -p gpu
#SBATCH --job-name=rollout-nucleus2-singlebubble
#SBATCH -o slurm-%x-%j.out
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --gres=gpu:A30:1
#SBATCH --time=02:00:00

# Rolls a trained nucleus2 model out over the test cases of the single bubble data:
#
#   sbatch slurm-hpc3/submit_nucleus2_rollout.sh <checkpoint> <model_cfg> [overrides...]
#
# where <model_cfg> names the config/model_cfg/nucleus2 file the model trained with, e.g.
# nucleus2_divfree_curl, and any Hydra overrides follow it, e.g. runtime options such as
# model_cfg.params.use_mass_transfer=true. Rollouts are written next to the checkpoint.
# SPLIT_DIR picks the split whose test cases are rolled out:
#
#   SPLIT_DIR=/share/crsp/lab/amowli/share/Bubbleml3/singlebubble-fc72-twall-fine sbatch ...
set -euo pipefail

CHECKPOINT=$1
MODEL_CFG=$2
shift 2

# sbatch passes on the submitting shell's PATH, which lacks uv when that shell is not a login shell
export PATH="$HOME/.local/bin:$PATH"

uv venv $TMPDIR/NUCLEUS
source $TMPDIR/NUCLEUS/bin/activate
# This make it so `__pycache__`` files also go on the compute node.
export PYTHONPYCACHE_DIR=$TMPDIR/pycache/
uv sync --no-cache --active --extra cu130
uv pip install -e .

SPLIT_DIR=${SPLIT_DIR:-/share/crsp/lab/amowli/share/Bubbleml3/singlebubble-fc72-twall}

python scripts/rollout.py \
    checkpoint_path=$CHECKPOINT \
    model_cfg=nucleus2/$MODEL_CFG \
    split_dir=$SPLIT_DIR \
    "$@"
