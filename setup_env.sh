#!/usr/bin/env bash
# Create the Python environment on the Plaksha HPC (run once, on the login node).
#   bash setup_env.sh
# PyTorch comes from the cluster's python module, which is built for its GPUs.
# Do NOT pip-install torch: older CUDA builds do not support the RTX PRO 6000 cards.
set -eo pipefail
cd "$(dirname "$0")"

module load python

python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --upgrade pip wheel
# --no-deps keeps pip from replacing the cluster's torch (0.28.0 pairs with torch 2.13)
pip install --no-deps "${TORCHVISION:-torchvision==0.28.0}"
# retry: installs onto the shared /home filesystem sometimes fail with "Bad address"
for i in 1 2 3; do pip install -r requirements.txt && break; [[ $i -lt 3 ]] || exit 1; sleep 5; done
# ultralytics also installs the desktop OpenCV, which needs libGL (missing here); keep only headless
pip uninstall -y opencv-python opencv-python-headless
pip install --no-deps opencv-python-headless

# sbatch writes its log before the job script starts, so this folder must already exist
mkdir -p logs

python - <<'PY'
import torch, torchvision, cv2, ultralytics
print("torch", torch.__version__, "from", torch.__file__)
print("torchvision", torchvision.__version__, "| cv2", cv2.__version__, "| ultralytics", ultralytics.__version__)
print("GPU visible:", torch.cuda.is_available(), "(False is normal on the login node)")
PY
echo "Environment ready. Activate it with: module load python && source .venv/bin/activate"
