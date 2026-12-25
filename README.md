# Does diffusion purification erase small people in drone images?

DL course project. Diffusion purification removes adversarial attacks by adding
noise and denoising with a diffusion model. In drone footage most people are only
5-20 px tall, so the same noise may also erase them. We measure person recall of a
drone detector on clean, attacked and purified VisDrone images, split by person
size and drone altitude.

**No training and no hand labelling.** Pretrained VisDrone YOLOv8, OpenAI's pretrained
256x256 diffusion model, VisDrone's own boxes and the NDFT altitude labels.

## Who owns what

| File | Owner | Purpose |
| --- | --- | --- |
| `src/data.py`, `scripts/prepare_data.py` | Palak | VisDrone person boxes, size buckets, eval subset |
| `src/ndft.py`, `scripts/inspect_ndft.py` | Palak | NDFT altitude labels per image |
| `src/detector.py`, `src/metrics.py`, `src/evaluate.py` | Palak | YOLO wrapper, matching, recall |
| `src/attack.py`, `scripts/run_attack.py` | Palak | PGD "make people vanish" attack |
| `scripts/run_attacked_sweep.py` | Palak | purify attacked images at each noise level |
| `src/purify_fast.py`, `scripts/run_eot.py` | Palak | differentiable few-step purifier + EOT adaptive attack |
| `src/purify.py` | **Partner** | purification: tile -> 20-step DDIM -> stitch (signature fixed, body to do; suggested code in the docstring) |
| clean sweep, noise-level analysis, visual audit | **Partner** | to be added by the partner |

## 1. Setup on the HPC (once, on a login node)

```bash
git clone <your-repo-url> && cd <repo>
# edit the "module load" lines in setup_env.sh for the cluster first
bash setup_env.sh                       # creates .venv, installs torch (CUDA 12.1) + requirements
source .venv/bin/activate
bash scripts/download_data.sh           # VisDrone val, NDFT labels, VisDrone YOLOv8m weights
bash scripts/download_data.sh --diffusion   # + guided-diffusion code and 2.2 GB checkpoint (needed for EOT)
python tests/test_units.py              # 10 quick checks, no GPU needed
```

If the cluster's CUDA driver is older, use `TORCH_INDEX=https://download.pytorch.org/whl/cu118 bash setup_env.sh`.
Compute nodes often have no internet, so always download on the login node.

## 2. Altitude labels (NDFT)

The NDFT archive (`meta_data.tar.gz`, from github.com/TAMU-VITA/UAV-NDFT) has no documented
format. Run:

```bash
python scripts/inspect_ndft.py
```

It lists every file, shows the first lines and how many VisDrone val image names each contains.
Then fill the `ndft:` block in `configs/config.yaml` (file, delimiter, name column, altitude column).
If the names do not match VisDrone2019, leave `file: null`: results are then split by size only.

## 3. Run order (SLURM)

Edit `--partition` (and module lines) in `slurm/*.sbatch` first, then from the repo root:

```bash
sbatch slurm/01_prepare_data.sbatch     # outputs/boxes.csv, outputs/eval_set.txt
sbatch slurm/smoke_test.sbatch          # 3 images end to end, catches problems early
sbatch slurm/02_baseline.sbatch         # outputs/baseline/clean_recall.csv
sbatch slurm/03_attack.sbatch           # outputs/attacked/*.png, outputs/attack/attacked_recall.csv
sbatch slurm/04_attacked_sweep.sbatch   # needs partner's purify(); outputs/attacked_sweep/
sbatch slurm/05_eot.sbatch              # outputs/eot/eot_recall.csv
```

Until the partner's `purify()` is ready, test step 4 with
`python scripts/run_attacked_sweep.py --identity`. The attack job resumes where it stopped
if it hits the time limit.

## Key settings (`configs/config.yaml`)

- Detector: `mshamrai/yolov8m-visdrone` (Hugging Face), input size 1280 so small people survive resizing.
- Size buckets by box height: under 16 px, 16-32 px, over 32 px.
- Matching: IoU >= 0.5, but >= 0.3 for boxes under 16 px (state this in the report).
- Attack: PGD, L-inf eps = 8/255, step 1/255, 20 steps, on full-resolution pixels.
- Evaluation subset: 100 VisDrone val images with people.
- Purification noise levels t*: 0.05, 0.10, 0.15, 0.20, 0.30 of the 1000 diffusion steps, each
  followed by a fixed 20-step DDIM reverse schedule (the full schedule would take 100+ GPU hours).
- Only tiles that contain a person are purified; all other pixels stay as they are.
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
- The attack's resize step is a differentiable copy of Ultralytics' letterbox, so the attack and
  the final evaluation see very slightly different inputs.
- VisDrone, the NDFT labels and the checkpoints are for academic research only.
- If the YOLO checkpoint fails to load in a recent Ultralytics, install `ultralytics==8.0.43`
  (the version on the model card) or switch to another VisDrone checkpoint in the config.
