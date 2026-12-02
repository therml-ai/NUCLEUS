#!/bin/bash
# Submits single bubble training jobs for every scripts/train/train_<model>.py, passing any
# Hydra overrides on to slurm-hpc3/submit_nucleus2_singlebubble_model.sh:
#
#   slurm-hpc3/submit_nucleus2_singlebubble_all.sh [overrides...]
#
# The divfree models get two jobs each, one scoring the divergence-free part of the velocity
# and one the full velocity. sbatch reads its time limit from SBATCH_TIMELIMIT, e.g.
# SBATCH_TIMELIMIT=48:00:00.
set -euo pipefail

# the jobs run from the directory they were submitted in, and find their train script from there
cd "$(dirname "${BASH_SOURCE[0]}")/.."

submit() {
    local job_name=$1
    shift
    sbatch --job-name="$job_name" slurm-hpc3/submit_nucleus2_singlebubble_model.sh "$@"
}

for train_script in scripts/train/train_*.py; do
    model=$(basename "$train_script" .py)
    model=${model#train_}
    case $model in
        nucleus2_moe_divfree_curl | nucleus2_moe_divfree_projection)
            # the overrides come first, so one given on the command line still wins
            submit "train-${model}-solenoidal-singlebubble" "$model" training.solenoidal_velocity_target=true "$@"
            submit "train-${model}-fullvel-singlebubble" "$model" training.solenoidal_velocity_target=false "$@"
            ;;
        *)
            submit "train-${model}-singlebubble" "$model" "$@"
            ;;
    esac
done
