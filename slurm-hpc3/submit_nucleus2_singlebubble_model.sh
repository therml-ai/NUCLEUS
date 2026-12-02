#!/bin/bash
#SBATCH -A amowli_lab_gpu
#SBATCH -p gpu
#SBATCH --job-name=train-nucleus2-singlebubble
#SBATCH -o slurm-%x-%j.out
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=75GB
#SBATCH --gres=gpu:A30:1
#SBATCH --tmp=250G
#SBATCH --time=24:00:00

# Trains one nucleus2 model on the single bubble data with a trapezoidal schedule: a 2000
# step warmup to a learning rate of 1e-3, held for 25000 steps, then a 10000 step cooldown:
#
#   sbatch --job-name=train-<model>-singlebubble slurm-hpc3/submit_nucleus2_singlebubble_model.sh <model> [overrides...]
#
# where <model> names a scripts/train/train_<model>.py, e.g. nucleus2_moe_divfree_curl, and
# any Hydra overrides follow it, replacing the defaults below. SPLIT_DIR picks the split to
# train on, the coarse single bubble split by default, e.g.
#
#   SPLIT_DIR=/share/crsp/lab/amowli/share/Bubbleml3/singlebubble-fc72-twall-fine sbatch ...
#
# slurm-hpc3/submit_nucleus2_singlebubble_all.sh submits every model.
set -euo pipefail

MODEL=$1
shift

uv venv $TMPDIR/NUCLEUS
source $TMPDIR/NUCLEUS/bin/activate
# This make it so `__pycache__`` files also go on the compute node.
export PYTHONPYCACHE_DIR=$TMPDIR/pycache/
# 1. `--no-cache` makes sure uv doesn't cache things in $HOME.
# 2. --active syncs to the currently activated environment. Otherwise, uv
#    tries to make another environment in the current directory.
# 3. --extra just gets stuff in pyproject.toml optional-dependencies
uv sync --no-cache --active --extra cu130
uv pip install -e .

# a directory made by boiling-data's scripts/split_dataset.py, holding the
# statistics.json that its scripts/bubbleml_statistics.py wrote for the train cases
SPLIT_DIR=${SPLIT_DIR:-/share/crsp/lab/amowli/share/Bubbleml3/singlebubble-fc72-twall}

# Reading the cases from CRSP starves the GPU, and holding the fine split in memory runs out
# of it, so the train and val cases go to the node-local $TMPDIR, as RCIC asks. Training
# never reads the test cases, which only need to exist for the split to load.
LOCAL_SPLIT_DIR=$TMPDIR/split
mkdir -p $LOCAL_SPLIT_DIR/train $LOCAL_SPLIT_DIR/val
cp $SPLIT_DIR/split.json $SPLIT_DIR/statistics.json $LOCAL_SPLIT_DIR/
ln -s $SPLIT_DIR/test $LOCAL_SPLIT_DIR/test
for split in train val; do
    ls $SPLIT_DIR/$split | xargs -P 4 -I{} cp $SPLIT_DIR/$split/{} $LOCAL_SPLIT_DIR/$split/
done
du -sh $LOCAL_SPLIT_DIR

# Logs and printed output go to node-local $TMPDIR while training, keeping them off /pub;
# checkpoints go to /pub. When the job ends, even early, each run's output.log is
# copied next to its checkpoints, since $TMPDIR is deleted with the job.
CHECKPOINT_DIR=/pub/afeeney/nucleus_logs
LOG_DIR=$TMPDIR/nucleus_logs
copy_output_logs() {
    for log in $LOG_DIR/*/output.log; do
        if [ -f "$log" ]; then
            cp "$log" "$CHECKPOINT_DIR/$(basename "$(dirname "$log")")/"
        fi
    done
}
trap copy_output_logs EXIT
# Slurm sends TERM at the time limit; exit so the EXIT trap still runs
trap 'exit 143' TERM

# Hydra takes the last value given for a key. The schedule's cooldown is a trapezoidal key,
# so another scheduler_cfg needs this script's scheduler lines changed, not an override.
python scripts/train/train_${MODEL}.py \
    split_dir=$LOCAL_SPLIT_DIR \
    model_cfg.params.processor_blocks=8 \
    model_cfg.params.embed_dim=512 \
    model_cfg.params.mlp_type=dense \
    model_cfg.params.num_experts=4 \
    model_cfg.params.moe_intermediate_dim=2048 \
    model_cfg.params.patch_size=16 \
    model_cfg.params.patching="Linear" \
    model_cfg.params.activation_dtype="bfloat16" \
    data.batch_size=16 \
    data.in_memory=false \
    loop.accumulate_grad_batches=1 \
    optim_cfg.params.lr=1e-3 \
    optim_cfg.params.weight_decay=1e-2 \
    loop.max_steps=37000 \
    scheduler_cfg=trapezoidal \
    scheduler_cfg.params.warmup=2000 \
    scheduler_cfg.params.cooldown=10000 \
    checkpoint_dir=$CHECKPOINT_DIR \
    log_dir=$LOG_DIR \
    "$@"
