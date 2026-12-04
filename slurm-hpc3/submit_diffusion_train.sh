#!/bin/bash
#SBATCH -A AMOWLI_LAB
#SBATCH -p free-gpu32
#SBATCH --job-name=diff-train
#SBATCH -o /data/homezvol1/tanishs4/%x-%j.out
#SBATCH -e /data/homezvol1/tanishs4/%x-%j.err
#SBATCH --nodes=1
#SBATCH --exclude=hpc3-gpu-n54-00
#SBATCH --requeue
#SBATCH --signal=B:USR1@90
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

project_dir="${NUCLEUS_PROJECT_DIR:-/pub/tanishs4/NUCLEUS}"
exec bash "$project_dir/slurm-hpc3/$launcher" --train "$@"
