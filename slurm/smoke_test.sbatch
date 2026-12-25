#!/usr/bin/env bash
#SBATCH --job-name=smoke_test
#SBATCH --partition=gpu          # EDIT
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Quick end-to-end check on 3 images before the long jobs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"; mkdir -p logs
source .venv/bin/activate
python tests/test_units.py
python scripts/run_attack.py --limit 3
python scripts/run_attacked_sweep.py --identity
