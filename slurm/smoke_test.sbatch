#!/usr/bin/env bash
#SBATCH --job-name=smoke_test
#SBATCH --partition=rtx
#SBATCH --gres=gpu:2g.48gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root (logs/ must exist first):  sbatch slurm/smoke_test.sbatch
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load python
source .venv/bin/activate
export PYTHONUNBUFFERED=1
nvidia-smi -L
# Quick end-to-end check of every step on a few images before the long jobs.
python tests/test_units.py
python scripts/run_attack.py --limit 3
python scripts/run_attacked_sweep.py --limit 3 --identity
python scripts/run_attacked_sweep.py --limit 3 --save-images
python scripts/run_clean_sweep.py --limit 3 --save-images
python scripts/run_eot.py --limit 1
