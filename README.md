# Does diffusion purification erase small people in drone images?

DL course project. Diffusion purification removes adversarial attacks by adding
noise and denoising with a diffusion model. In drone footage most people are only
5-20 px tall, so the same noise may also erase them. We measure person recall of a
drone detector on clean, attacked and purified VisDrone images, split by person
size and drone altitude.

**No training and no hand labelling.** Pretrained VisDrone YOLOv8, OpenAI's pretrained
256x256 diffusion model, VisDrone's own boxes and the NDFT altitude labels.

**Results of the full run: [results/README.md](results/README.md).**
Final report: [notebooks/final_report.ipynb](notebooks/final_report.ipynb) (reads `results/`, no GPU needed).

## Who owns what

| File | Owner | Purpose |
| --- | --- | --- |
| `src/data.py`, `scripts/prepare_data.py` | Palak | VisDrone person boxes, size buckets, eval subset |
| `src/ndft.py`, `scripts/inspect_ndft.py` | Palak | NDFT altitude labels per image |
| `src/detector.py`, `src/metrics.py`, `src/evaluate.py` | Palak | YOLO wrapper, matching, recall |
| `src/attack.py`, `scripts/run_attack.py` | Palak | PGD "make people vanish" attack |
| `scripts/run_attacked_sweep.py` | Palak | purify attacked images at each noise level |
| `src/purify_fast.py`, `scripts/run_eot.py` | Palak | differentiable few-step purifier + EOT adaptive attack |
| `src/purify.py` | **Partner** | purification: tile -> 20-step DDIM -> stitch |
| `scripts/run_clean_sweep.py` | **Partner** | purify clean images at each noise level (Plot 1) |
| `src/sweep.py` | shared | the loop both sweeps use: purify, detect, time, save, resume |
| `scripts/make_figures.py` | **Partner** | noise-level choice, plots, tables, visual audit |

## 1. Setup on the HPC (once, on a login node)

```bash
git clone <your-repo-url> && cd <repo>
bash setup_env.sh                       # .venv on top of the cluster's own PyTorch; also creates logs/
module load python && source .venv/bin/activate
bash scripts/download_data.sh           # VisDrone val, NDFT labels, VisDrone YOLOv8m weights
bash scripts/download_data.sh --diffusion   # + guided-diffusion code and 2.2 GB checkpoint (needed for all purification)
python tests/test_units.py              # quick checks, no GPU needed
```

Do not pip-install PyTorch: the cluster's `python` module has a build made for its GPUs.
`/home` is small, so link the big output folder to scratch (and copy final tables back, scratch is purged):
`mkdir -p /scratch/$USER/drone-purification/outputs && ln -s /scratch/$USER/drone-purification/outputs outputs`

Compute nodes often have no internet, so always download on the login node.

## 2. Altitude labels (NDFT)

The NDFT archive (`meta_data.tar.gz`, from github.com/TAMU-VITA/UAV-NDFT) has one file per
image with nine 0/1 flags. The format is undocumented; `src/ndft.py` explains how the altitude
flags were identified. Labels are read automatically. To check them:

```bash
python scripts/inspect_ndft.py
```

541 of the 548 val images have a valid label: 438 low, 78 medium, 25 high.

## 3. Run order (SLURM)

The jobs are set up for the Plaksha HPC (partition `rtx`, any free GPU, 48 GB or more). From the repo root:

```bash
sbatch slurm/01_prepare_data.sbatch     # outputs/boxes.csv, outputs/eval_set.txt
sbatch slurm/smoke_test.sbatch          # 3 images through every step, catches problems early
sbatch slurm/02_baseline.sbatch         # outputs/baseline/clean_recall.csv
sbatch slurm/03_attack.sbatch           # outputs/attacked/*.png, outputs/attack/attacked_recall.csv
sbatch slurm/04_attacked_sweep.sbatch   # outputs/attacked_sweep/ (Plot 2)
sbatch slurm/05_eot.sbatch              # outputs/eot/eot_recall.csv (Table 2)
sbatch slurm/06_clean_sweep.sbatch      # outputs/clean_sweep/ (Plot 1)
python scripts/make_figures.py          # after all jobs: outputs/figures/ (plots, tables, picture audit)
```

Create `logs/` before the first `sbatch` (`setup_env.sh` does it), or job output is lost.
`--limit N` runs a script on N images and writes to its own `*_limitN` folder.
`run_attacked_sweep.py --identity` tests the pipeline without purifying, in `outputs/identity_test`.
The attack resumes per image and the sweeps per noise level. If you change a setting, they stop
and name the old results folder to move or delete, so results are never mixed.

## Key settings (`configs/config.yaml`)

- Detector: `mshamrai/yolov8m-visdrone` (Hugging Face), input size 1280 so small people survive resizing.
- Size buckets by box height: under 16 px, 16-32 px, over 32 px.
- Matching: IoU >= 0.5, but >= 0.3 for boxes under 16 px (state this in the report).
- Attack: PGD, L-inf eps = 8/255, step 1/255, 20 steps, on full-resolution pixels.
- Evaluation subset: 100 VisDrone val images with people, chosen by altitude (38 low, 38 medium,
  all 24 high). Overall recall therefore describes this mix, not typical VisDrone images.
- Purification noise levels t*: 0.05, 0.10, 0.15, 0.20, 0.30 of the 1000 diffusion steps, each
  followed by a fixed 20-step DDIM reverse schedule (the full schedule would take 100+ GPU hours).
- Only tiles that contain a person are purified; all other pixels stay as they are.
- Purification runs `purify.batch_size` tiles at a time; lower it if the GPU runs out of memory.
- Tiles: 256x256 with 32 px overlap, stitched back so the detector sees the full image.
- EOT: 30 images, 512x512 crops around people, 4-step DDIM purifier, 4 samples per step.

## Why tiles

The diffusion model only accepts 256x256 inputs, while VisDrone images are about 1,400-2,000 px
wide. Shrinking a whole image would shrink a 15 px person to about 2 px before purification even
runs. Cutting the full-resolution image into overlapping tiles, purifying each and stitching them
back keeps every person at their real size, so any person lost is lost to purification.

## Tracking runs

No MLflow or DVC needed. Every output folder gets `config_used.yaml` and `run_info.txt`
(time, git commit, whether there were uncommitted changes). Commit before each HPC run.

## Known limitations (say these in the report)

- The diffusion model is trained on ImageNet, not aerial images (domain gap).
- Purification uses a 20-step DDIM schedule; the EOT attack uses a 4-step one on 512x512 crops.
  The adaptive attack was therefore not tested against the 20-step purifier.
- Tiles to purify are chosen with the true person boxes. A real defence would not know them.
- Recall is the main metric. `unmatched_per_image` shows if purification adds false detections,
  but it is not true precision because VisDrone has ignored regions.
- Size buckets use original pixels. The detector resizes to 1280 px, so a 16 px person in a
  1920 px image is only about 11 px to it, before any purification.
- The altitude flags were inferred, not documented by the NDFT authors. High-altitude images are
  rare (25 of 541) and mostly straight-down views, so altitude and view angle are mixed there.
- Report size x altitude together: people also look smaller from higher up.
- The attack's resize step is a differentiable copy of Ultralytics' letterbox, so the attack and
  the final evaluation see very slightly different inputs.
- VisDrone, the NDFT labels and the checkpoints are for academic research only.
- If the YOLO checkpoint fails to load in a recent Ultralytics, install `ultralytics==8.0.43`
  (the version on the model card) or switch to another VisDrone checkpoint in the config.
