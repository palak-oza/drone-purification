#!/usr/bin/env bash
#SBATCH --job-name=01_prepare_data
#SBATCH --partition=rtx
# no GPU needed; the cluster has no separate CPU partition
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root (logs/ must exist first):  sbatch slurm/01_prepare_data.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load python
source .venv/bin/activate
export PYTHONUNBUFFERED=1
python scripts/prepare_data.py
