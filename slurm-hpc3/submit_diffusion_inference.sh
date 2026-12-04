#!/bin/bash
#SBATCH -A AMOWLI_LAB
#SBATCH -p free-gpu32
#SBATCH --job-name=diff-inference
#SBATCH -o /data/homezvol1/tanishs4/%x-%j.out
#SBATCH -e /data/homezvol1/tanishs4/%x-%j.err
#SBATCH --nodes=1
#SBATCH --exclude=hpc3-gpu-n54-00
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --gres=gpu:RTX6000:1
#SBATCH --time=12:00:00
#SBATCH --mail-user=tanishs4@uci.edu
#SBATCH --mail-type=BEGIN,END

set -euo pipefail

launcher=submit_diffusion_single.sh
if [[ "${1:-}" == --nmoe ]]; then
    launcher=submit_diffusion_nmoe.sh
    shift
fi
if (( $# < 1 )); then
    echo "Usage: sbatch $0 [--nmoe] CHECKPOINT [Hydra overrides...]" >&2
    exit 2
fi

checkpoint="$1"
shift
if [[ "$checkpoint" != /* ]]; then
    checkpoint="${SLURM_SUBMIT_DIR:-$PWD}/$checkpoint"
fi
if [[ ! -f "$checkpoint" && ! -d "$checkpoint" ]]; then
    echo "Diffusion checkpoint not found: $checkpoint" >&2
    exit 1
fi

export DIFFUSION_INFERENCE_CHECKPOINT="$checkpoint"
project_dir="${NUCLEUS_PROJECT_DIR:-/pub/tanishs4/NUCLEUS}"
exec bash "$project_dir/slurm-hpc3/$launcher" --inference "$@"
