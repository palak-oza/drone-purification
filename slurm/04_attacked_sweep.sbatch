#!/usr/bin/env bash
#SBATCH --job-name=04_attacked_sweep
#SBATCH --partition=gpu          # EDIT: your GPU partition name (sinfo to list)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root:  sbatch slurm/04_attacked_sweep.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
# module load python/3.10 cuda/12.1   # EDIT: same modules as setup_env.sh
source .venv/bin/activate
nvidia-smi || true
python scripts/run_attacked_sweep.py
