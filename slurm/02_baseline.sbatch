#!/usr/bin/env bash
#SBATCH --job-name=02_baseline
#SBATCH --partition=gpu          # EDIT: your GPU partition name (sinfo to list)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root:  sbatch slurm/02_baseline.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
# module load python/3.10 cuda/12.1   # EDIT: same modules as setup_env.sh
source .venv/bin/activate
nvidia-smi || true
python scripts/run_baseline.py
