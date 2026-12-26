#!/usr/bin/env bash
# Download everything the project needs. Run on a LOGIN node (compute nodes
# often have no internet), with the venv active:
#   source .venv/bin/activate
#   bash scripts/download_data.sh            # data + detector + NDFT labels
#   bash scripts/download_data.sh --diffusion # also guided-diffusion code + 2.2 GB checkpoint
# Safe to re-run: finished downloads are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data weights third_party

WITH_DIFFUSION=0
[[ "${1:-}" == "--diffusion" ]] && WITH_DIFFUSION=1

# 1) VisDrone2019-DET val (548 images + annotations, academic use only)
ASSETS="https://github.com/ultralytics/assets/releases/download/v0.0.0"
if [[ ! -d data/VisDrone2019-DET-val/images ]]; then
  echo "[download] VisDrone2019-DET-val"
  curl -L --fail -o data/VisDrone2019-DET-val.zip "$ASSETS/VisDrone2019-DET-val.zip"
  unzip -q data/VisDrone2019-DET-val.zip -d data/
  rm data/VisDrone2019-DET-val.zip
fi
ls data/VisDrone2019-DET-val

# 2) NDFT VisDrone meta-data (altitude / view / weather), Wu et al. ICCV 2019
#    Public Google Drive file linked from github.com/TAMU-VITA/UAV-NDFT
if [[ ! -d data/ndft_meta ]] || [[ -z "$(ls -A data/ndft_meta 2>/dev/null)" ]]; then
  echo "[download] NDFT meta_data.tar.gz"
  mkdir -p data/ndft_meta
  gdown 1FcdPJXggs31HpYsNfqyZFMsI3qwPB54Q -O data/ndft_meta_data.tar.gz
  tar -xzf data/ndft_meta_data.tar.gz -C data/ndft_meta
fi
echo "[download] NDFT files:"; find data/ndft_meta -maxdepth 3 | sed -n 1,20p   # not head: with pipefail it ends the script

# 3) Pretrained VisDrone YOLOv8m (no training needed)
if [[ ! -f weights/yolov8m-visdrone/best.pt ]]; then
  echo "[download] mshamrai/yolov8m-visdrone"
  python - <<'EOF'
from huggingface_hub import hf_hub_download
path = hf_hub_download("mshamrai/yolov8m-visdrone", "best.pt", local_dir="weights/yolov8m-visdrone")
print("saved", path)
EOF
fi

# 4) Optional: diffusion code + checkpoint (shared with partner; needed for run_eot.py)
if [[ $WITH_DIFFUSION -eq 1 ]]; then
  if [[ ! -d third_party/guided-diffusion ]]; then
    git clone --depth 1 https://github.com/openai/guided-diffusion third_party/guided-diffusion
  fi
  if [[ ! -f weights/256x256_diffusion_uncond.pt ]]; then
    echo "[download] 256x256_diffusion_uncond.pt (2.2 GB)"
    # download to .part and rename at the end, so a cut-off file is never taken as complete;
    # re-running continues where it stopped (about 45 minutes at 0.8 MB/s)
    curl -L --fail -C - --retry 5 -o weights/256x256_diffusion_uncond.pt.part \
      https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt
    mv weights/256x256_diffusion_uncond.pt.part weights/256x256_diffusion_uncond.pt
  fi
fi
echo "[download] done"
