#!/usr/bin/env bash
#SBATCH --job-name=02_baseline
#SBATCH --partition=rtx
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root (logs/ must exist first):  sbatch slurm/02_baseline.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load python
source .venv/bin/activate
export PYTHONUNBUFFERED=1
nvidia-smi -L
python scripts/run_baseline.py
