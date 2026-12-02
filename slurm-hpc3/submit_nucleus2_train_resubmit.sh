#!/bin/bash
#SBATCH -A amowli_lab_gpu
#SBATCH -p free-gpu
#SBATCH --job-name=train-nucleus2-resubmit
#SBATCH -o slurm-%x-%j.out
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=75GB
#SBATCH --gres=gpu:A30:1
#SBATCH --tmp=250G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@300

# Trains one nucleus2 model on a preemptible partition, resubmitting itself when the job is
# preempted or reaches its time limit, until training finishes:
#
#   sbatch slurm-hpc3/submit_nucleus2_train_resubmit.sh <model> [overrides...]
#
# where <model> names a scripts/train/train_<model>.py, e.g. nucleus2_moe, and any Hydra
# overrides follow it. Submit from the repo root. SPLIT_DIR picks the split to train on.
#
# Every job of a run writes to the same run directory, CHECKPOINT_DIR/<run name>, and the
# same wandb run: the first job names the run <model>_<date>_<job id> and passes the name on.
# A resubmitted job resumes from that run's checkpoints/last.pt.
#
# Training catches SIGTERM, finishes its step and saves last.pt. SLURM sends SIGTERM when
# it preempts or cancels the job; USR1 (from --signal above) arrives 5 minutes before the
# time limit and is forwarded to training as SIGTERM, giving the save more time. The job
# resubmits itself as soon as either signal arrives, before the save, since SLURM kills it
# when the preemption grace period ends; the next job starts at least 2 minutes later.
#
# To stop a run for good: touch CHECKPOINT_DIR/<run name>/STOP, then scancel the job.
# A crash (non-zero exit) is never resubmitted, and a run is resubmitted at most
# MAX_RESUBMITS times. sbatch options given on the command line other than the job name,
# partition and account are not carried over to resubmitted jobs: set them above instead.
set -euo pipefail

MODEL=$1
shift
TRAINING_OVERRIDES=("$@")

export PATH="$HOME/.local/bin:$PATH"
# the environment for resubmitting, before the job-local venv changes PATH
SUBMIT_PATH=$PATH

RUN_NAME=${RUN_NAME:-${MODEL}_$(date +%F)_${SLURM_JOB_ID}}
RESUBMITS=${RESUBMITS:-0}
MAX_RESUBMITS=${MAX_RESUBMITS:-20}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-/pub/afeeney/nucleus_logs}
RUN_CHECKPOINT_DIR=$CHECKPOINT_DIR/$RUN_NAME
LAST_CHECKPOINT=$RUN_CHECKPOINT_DIR/checkpoints/last.pt
echo "run $RUN_NAME, job $SLURM_JOB_ID, resubmit $RESUBMITS of at most $MAX_RESUBMITS"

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

# Reading the cases from CRSP starves the GPU, so the train and val cases go to the
# node-local $TMPDIR, as RCIC asks. Training never reads the test cases, which only need
# to exist for the split to load.
LOCAL_SPLIT_DIR=$TMPDIR/split
mkdir -p $LOCAL_SPLIT_DIR/train $LOCAL_SPLIT_DIR/val
cp $SPLIT_DIR/split.json $SPLIT_DIR/statistics.json $LOCAL_SPLIT_DIR/
ln -s $SPLIT_DIR/test $LOCAL_SPLIT_DIR/test
for split in train val; do
    ls $SPLIT_DIR/$split | xargs -P 4 -I{} cp $SPLIT_DIR/$split/{} $LOCAL_SPLIT_DIR/$split/
done
du -sh $LOCAL_SPLIT_DIR

# Logs and printed output go to node-local $TMPDIR while training, keeping them off /pub.
# When the job ends, even early, its output.log is appended to the run's output.log next to
# the checkpoints, so the run's log covers every job.
LOG_DIR=$TMPDIR/nucleus_logs
append_output_log() {
    local log=$LOG_DIR/$RUN_NAME/output.log
    if [ -f "$log" ]; then
        echo "===== job $SLURM_JOB_ID (resubmit $RESUBMITS) =====" >> "$RUN_CHECKPOINT_DIR/output.log"
        cat "$log" >> "$RUN_CHECKPOINT_DIR/output.log"
    fi
}
trap append_output_log EXIT

resubmit() {
    local script
    script=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')
    # drop this job's scratch directory and venv from the environment sbatch passes on.
    # --begin gives this job's checkpoint save time to finish before the next job reads it.
    env -u TMPDIR -u VIRTUAL_ENV -u PYTHONPYCACHE_DIR PATH="$SUBMIT_PATH" \
        RUN_NAME="$RUN_NAME" RESUBMITS=$((RESUBMITS + 1)) MAX_RESUBMITS="$MAX_RESUBMITS" \
        SPLIT_DIR="$SPLIT_DIR" CHECKPOINT_DIR="$CHECKPOINT_DIR" \
        sbatch --begin=now+120 --job-name="$SLURM_JOB_NAME" --partition="$SLURM_JOB_PARTITION" \
        --account="$SLURM_JOB_ACCOUNT" "$script" "$MODEL" ${TRAINING_OVERRIDES[@]+"${TRAINING_OVERRIDES[@]}"}
}

resubmit_unless_stopped() {
    if [ -e "$RUN_CHECKPOINT_DIR/STOP" ]; then
        echo "found $RUN_CHECKPOINT_DIR/STOP; not resubmitting"
    elif [ "$RESUBMITS" -ge "$MAX_RESUBMITS" ]; then
        echo "reached MAX_RESUBMITS=$MAX_RESUBMITS; not resubmitting"
    else
        resubmit && RESUBMITTED=1
    fi
}

STOPPING=0
RESUBMITTED=0
TRAINING_PID=
stop_training() {
    # USR1 before the time limit and SLURM's TERM at it can both arrive
    if [ "$STOPPING" -eq 1 ]; then
        return
    fi
    STOPPING=1
    echo "[$(date)] signal received: stopping training and resubmitting"
    # SLURM signals training directly on preemption too; a second SIGTERM is harmless
    if [ -n "$TRAINING_PID" ]; then
        kill -TERM "$TRAINING_PID" 2>/dev/null || true
    fi
    # resubmit now rather than after the save: SLURM kills the whole job once the
    # preemption grace period ends, and a slow save to /pub could outlast it
    resubmit_unless_stopped
}
trap stop_training TERM USR1

RESUME_OVERRIDES=()
if [ -f "$LAST_CHECKPOINT" ]; then
    echo "resuming from $LAST_CHECKPOINT"
    RESUME_OVERRIDES=(checkpoint_path=$LAST_CHECKPOINT)
fi

# Hydra takes the last value given for a key. The schedule's cooldown is a trapezoidal key,
# so another scheduler_cfg needs this script's scheduler lines changed, not an override.
# Training runs in the background so the traps above run as soon as a signal arrives.
# The ${array[@]+...} forms expand an empty array to nothing under set -u on bash < 4.4.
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
    run_name=$RUN_NAME \
    ${RESUME_OVERRIDES[@]+"${RESUME_OVERRIDES[@]}"} \
    ${TRAINING_OVERRIDES[@]+"${TRAINING_OVERRIDES[@]}"} &
TRAINING_PID=$!

# wait returns early, with a status above 128, when a trapped signal arrives while
# training is still saving its checkpoint; keep waiting until training has exited
while true; do
    wait "$TRAINING_PID" && TRAINING_STATUS=0 || TRAINING_STATUS=$?
    if ! kill -0 "$TRAINING_PID" 2>/dev/null; then
        break
    fi
done
echo "training exited with status $TRAINING_STATUS"

if [ "$TRAINING_STATUS" -ne 0 ]; then
    if [ "$RESUBMITTED" -eq 1 ]; then
        echo "training failed after a signal; the resubmitted job resumes from the last checkpoint"
    else
        echo "training failed; not resubmitting"
    fi
    exit "$TRAINING_STATUS"
elif [ "$STOPPING" -eq 0 ]; then
    echo "training finished"
fi
