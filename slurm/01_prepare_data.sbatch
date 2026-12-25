#!/usr/bin/env bash
#SBATCH --job-name=01_prepare_data
#SBATCH --partition=cpu          # EDIT: any CPU partition (no GPU needed)
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root:  sbatch slurm/01_prepare_data.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
# module load python/3.10 cuda/12.1   # EDIT: same modules as setup_env.sh
source .venv/bin/activate
nvidia-smi || true
python scripts/prepare_data.py
