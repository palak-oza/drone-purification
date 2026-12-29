# Does diffusion purification erase small people in drone images?

Diffusion purification is a popular defence against adversarial attacks: it adds noise to an
image and lets a pretrained diffusion model denoise it, which washes out the attack. The same
noise can also wash out real detail. In drone footage most people are only 5-20 px tall, so we
test whether purification, while removing an attack, also erases these small people.

We measure person recall of a drone detector on clean, attacked and purified VisDrone images,
split by person size and drone altitude. **No model is trained and nothing is labelled by hand.**

- Results: [results/README.md](results/README.md)
- Final report: [notebooks/final_report.ipynb](notebooks/final_report.ipynb) (reads `results/`, no GPU needed)

## Main findings

100 VisDrone val images (38 low, 38 medium, 24 high altitude), 2,257 people.
Recall at the chosen noise level, 10% of the diffusion steps:

| Person size | Clean | Clean + purified | Attacked | Attacked + purified |
| --- | --- | --- | --- | --- |
| Small (under 16 px) | 32% | 24% | 0% | 16% |
| Medium (16-32 px) | 64% | 55% | 0% | 44% |
| Large (32 px or more) | 79% | 75% | 0% | 64% |

1. **Purification erases small people.** On clean images it removes 24% of small-person recall
   (95% interval 15-33%) but only 4% of large-person recall (1-8%).
2. **It only partly undoes the attack.** PGD drives recall to 0%; purification brings it back
   to 16-64% depending on size, always below the clean level.
3. **An adaptive attack defeats it.** Against the 4-step purifier, recall after purification
   falls from 48% (ordinary attack) to 2% (EOT attack). 30 crops, 356 people.
4. **High altitude is worst.** Relative loss on clean images is 23% at high altitude vs 11% at
   low and medium altitude combined. Most high-altitude people are small, so this mixes size
   and altitude.

## Method

| Component | What we use |
| --- | --- |
| Images and boxes | VisDrone2019-DET val; person boxes (`pedestrian`, `people`) from VisDrone's own annotations |
| Altitude | NDFT VisDrone meta-data (Wu et al., ICCV 2019): low / medium / high per image |
| Detector | YOLOv8m trained on VisDrone (`mshamrai/yolov8m-visdrone`), input size 1280 |
| Diffusion model | OpenAI's ImageNet 256x256 unconditional model (guided-diffusion) |
| Attack | PGD that pushes down person scores: L-inf eps 8/255, step 1/255, 20 steps, full-resolution pixels |
| Purification | noise to level t* (5, 10, 15, 20, 30% of 1000 steps), then a 20-step DDIM reverse schedule |
| Adaptive attack | EOT-PGD through a 4-step differentiable purifier, 512x512 crops around people, 4 samples per step |

**Evaluation set.** 100 val images with people: 38 low, 38 medium and all 24 high-altitude
images. A random 100 contained only one high-altitude image. Overall recall describes this mix,
not typical VisDrone images.

**Measurement.** Person recall per size bucket (box height under 16 px, 16-32 px, over 32 px)
and altitude, with 95% bootstrap intervals over images. A detection matches a person at IoU 0.5,
or 0.3 for boxes under 16 px.

**Why tiles.** The diffusion model only accepts 256x256 inputs, while VisDrone images are about
1,400-2,000 px wide. Shrinking a whole image would turn a 15 px person into about 2 px before
purification even runs. Each full-resolution image is cut into 256x256 tiles with 32 px overlap,
each tile is purified, and the tiles are stitched back, so the detector sees the full image and
any person lost is lost to purification. Only tiles that contain a person are purified.

**Altitude labels.** The NDFT archive has one file per image with nine undocumented 0/1 flags.
`src/ndft.py` explains how the altitude flags were identified. 541 of the 548 val images have a
valid label: 438 low, 78 medium, 25 high.

## Work contribution

| File | Owner | Purpose |
| --- | --- | --- |
| `src/data.py`, `scripts/prepare_data.py` | Palak, Neeti | VisDrone person boxes, size buckets; Neeti: selection by altitude, safe file writes |
| `src/ndft.py`, `scripts/inspect_ndft.py` | Palak, Neeti | NDFT altitude labels per image; Neeti: parsing of the altitude flags |
| `src/detector.py`, `src/metrics.py`, `src/evaluate.py` | Palak, Neeti | YOLO wrapper, matching, recall; Neeti: size x altitude table, unmatched detections |
| `src/attack.py`, `scripts/run_attack.py` | Palak | PGD "make people vanish" attack |
| `scripts/run_attacked_sweep.py` | Palak | purify attacked images at each noise level |
| `src/purify_fast.py`, `scripts/run_eot.py` | Palak, Neeti | differentiable few-step purifier + EOT adaptive attack; Neeti: checkpointing fix, seeding, baseline rows |
| `src/config.py` | Palak, Neeti | config loading and run snapshots; Neeti: settings check so results are never mixed |
| `src/purify.py` | Neeti | purification: tile -> 20-step DDIM -> stitch |
| `scripts/run_clean_sweep.py` | Neeti | purify clean images at each noise level (Plot 1) |
| `src/sweep.py` | Neeti | the loop both sweeps use: purify, detect, time, save, resume |
| `scripts/make_figures.py` | Neeti | noise-level choice, plots, tables, visual audit |
| `setup_env.sh`, `scripts/download_data.sh`, `slurm/` | Palak, Neeti | environment, downloads and HPC jobs; Neeti: adapted to the Plaksha HPC |
| `tests/test_units.py` | Palak, Neeti | unit tests (10 + 8) |
| Full run on the Plaksha HPC (`results/`) | Neeti | all jobs, checks of the saved images, final tables and plots |
| `notebooks/final_report.ipynb` | Neeti | final report notebook |

## Setup (Linux machine with an NVIDIA GPU)

```bash
git clone https://github.com/palak-oza/drone-purification.git && cd drone-purification
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision            # pick the build for your CUDA version (pytorch.org)
pip install -r requirements.txt
bash scripts/download_data.sh --diffusion   # VisDrone val, NDFT labels, YOLO weights, diffusion code + 2.2 GB checkpoint
python tests/test_units.py               # 18 tests, no GPU needed
```

On the Plaksha HPC use `bash setup_env.sh` instead of the `venv` and `pip` lines: it builds on
the cluster's own PyTorch. Download on the login node, since compute nodes have no internet.

**GPU.** Purification runs in batches of `purify.batch_size` tiles (8 by default); lower it if
the GPU runs out of memory. The EOT attack peaked at 17.4 GiB, so use a GPU with 24 GB or more.
Purification took about 5 s per image per noise level.

## Runs

Run from the repo root, in this order:

```bash
python scripts/prepare_data.py           # evaluation set: outputs/boxes.csv
python scripts/run_baseline.py           # clean recall
python scripts/run_attack.py             # PGD attack, attacked images and recall
python scripts/run_clean_sweep.py        # purify clean images at each noise level (Plot 1)
python scripts/run_attacked_sweep.py     # purify attacked images at each noise level (Plot 2)
python scripts/run_eot.py                # adaptive attack (Table 2)
python scripts/make_figures.py           # noise-level choice, plots, tables, visual audit
```

Each step has a matching SLURM job in `slurm/` for the Plaksha HPC (`sbatch slurm/<job>.sbatch`;
`logs/` must exist first). `--limit N` runs a step on N images in its own folder. The attack
resumes per image and the sweeps per noise level; if a setting changes, they stop instead of
mixing old and new results. Every output folder records the config and git commit used.

## Results files

| File | Content |
| --- | --- |
| `results/plot1_clean_recall.png` | clean recall vs noise level, by size |
| `results/plot2_attacked_recall.png` | clean and attacked recall vs noise level, by size |
| `results/table1_size_altitude.csv` | recall by size and altitude at 10% |
| `results/table1_all_levels.csv` | the same at every noise level |
| `results/table2_adaptive_attack.csv` | ordinary vs adaptive attack |
| `results/recall_intervals.csv` | recall with 95% intervals, every condition |
| `results/per_person.csv`, `results/per_person_eot.csv` | found or missed, one row per person |
| `results/detections.csv` | detections, unmatched detections and seconds per image |

## Limitations

- The diffusion model is trained on ImageNet, not aerial images.
- The adaptive attack was run against the 4-step purifier only, not the 20-step one used
  everywhere else. The two behave differently on small people: in the EOT crops the 4-step
  purifier leaves small-person recall unchanged (33% before and after).
- Tiles to purify are chosen with the true person boxes, which a real defence would not know.
- The 10% noise level was chosen on the same 100 images that are reported (lowest level within
  2 points of the best attacked + purified recall), which slightly favours the defence.
- The altitude flags were inferred, not documented. Only "high" is clearly separated by person
  size (median height 10 px, against 26 px low and 24 px medium), so low vs medium is unverified.
  High-altitude images are mostly straight-down views, so altitude and view angle are mixed.
- Recall is the main metric. Unmatched detections are reported, but they are not true precision
  because VisDrone has ignored regions.
- Size buckets use original pixels; the detector resizes to 1280 px, so a 16 px person in a
  1920 px image is about 11 px to it.
- Every image uses the same purification seed (paired comparison, no averaging over noise).
- The attack's resize step is a differentiable copy of Ultralytics' letterbox, so attack and
  evaluation see very slightly different inputs. Repeated attack runs can differ slightly on GPU.
- VisDrone, the NDFT labels and the checkpoints are for academic research only.
