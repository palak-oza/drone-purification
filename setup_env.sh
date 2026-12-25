#!/usr/bin/env bash
# Create the Python environment on the HPC (run once, on a login node).
#   bash setup_env.sh
# Edit the module lines for your cluster (check with: module avail python cuda).
set -euo pipefail
cd "$(dirname "$0")"

# --- cluster modules (EDIT for Plaksha HPC) -------------------------------
# module load python/3.10
# module load cuda/12.1

PYTHON="${PYTHON:-python3}"
# PyTorch wheel matching the cluster CUDA driver (cu121 = CUDA 12.1; use cu118 for older drivers)
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"

"$PYTHON" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install torch torchvision --index-url "$TORCH_INDEX"
pip install -r requirements.txt

python - <<'EOF'
import torch, ultralytics
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("ultralytics", ultralytics.__version__)
EOF
echo "Environment ready. Activate it with: source .venv/bin/activate"
