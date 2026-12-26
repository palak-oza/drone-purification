#!/usr/bin/env bash
#SBATCH --job-name=04_attacked_sweep
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root (logs/ must exist first):  sbatch slurm/04_attacked_sweep.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load python
source .venv/bin/activate
export PYTHONUNBUFFERED=1
nvidia-smi -L
python scripts/run_attacked_sweep.py --save-images
