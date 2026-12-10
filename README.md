# Lightweight Pothole Detection for Vehicle-Based Road Monitoring

**CSE36501 Deep Learning · UNIST · Fall 2026**

Potholes are found today by road-agency inspections or citizen reports, so small potholes and
those on rural roads are reported late or never. Autonomous vehicles could detect potholes and
report them automatically — but only if the detector is cheap enough to run **alongside** the
driving stack. This project asks how small and fast such a detector can be while staying accurate
and reliable on the road.

The final model is a **YOLO26-n 640+480 ensemble**: it detects potholes at **0.595 mAP50**,
runs in **~20 ms/frame on CPU**, and ranks first on our efficiency score across 14 candidates.

![Final model detecting potholes on dashcam frames from four countries](outputs/figures/fig_qual_models_grid.png)

---

## Research questions

- **RQ1 — Trade-off.** How small and fast can a pothole detector be while keeping useful accuracy?
- **RQ2 — Levers.** Which efficiency lever costs the least accuracy: a smaller model, a lower
  input resolution, a lightweight module design, or reduced precision?
- **RQ3 — Reliability.** Does an efficient model stay reliable in the conditions a car meets —
  other countries and cameras, and rain?

Every model is reported as **accuracy** (mAP50, mAP50-95, recall, small-object AP) versus **cost**
(parameters, GFLOPs, FPS on GPU and CPU). Test sets: **A** (RDD2022 test, the main set),
**B1–B3** (A with synthetic drizzle / heavy / torrential rain), **C** (MWPD normal) and
**D** (MWPD rainy).

---

## Key findings

We rank every candidate with a single **efficiency-first** score, the **Pothole Efficiency Score (PES)**:

```
PES = 0.50 · accuracy(mAP50 on A)  +  0.25 · GFLOPs  +  0.25 · CPU latency
```

Accuracy carries half the weight; compute and latency together carry the other half. The two cost
axes are inverted (cheaper is better) and every axis is min-max normalised across all candidates.

| Rank | Model | mAP50 (A) | GFLOPs | CPU ms/img | PES |
|---:|---|---:|---:|---:|---:|
| **1** | **YOLO26-n 640+480 ensemble (final pick)** | **0.595** | 9.1 | 20.1 | **0.95** |
| 2 | YOLO26-n 480+320 ensemble | 0.567 | 4.7 | 14.6 | 0.86 |
| 3 | YOLO26-n + knowledge distillation | 0.558 | 5.9 | 12.1 | 0.83 |
| 6 | YOLO26-n @640 (single baseline) | 0.551 | 5.9 | 11.6 | 0.80 |
| 14 | RT-DETR-L (accuracy reference) | 0.572 | 109.2 | 117.2 | 0.41 |

**What moved accuracy, and at what cost** (mean of seeds 42/43; "better"/"worse" = gap larger than
the summed seed std):

![mAP50 versus GFLOPs across model size, resolution, distillation and ensembles](outputs/figures/fig_map50_vs_gflops.png)

- **Scaling up barely helps.** YOLO26-s and RT-DETR-L reach only ~0.57 mAP50 for 4–20× the compute —
  not significant over the nano baseline. Accuracy on this task is capped by the data, not the model.
- **Resolution is the cheapest lever.** 640→480 keeps accuracy within noise at ~half the GFLOPs;
  320 and the bottom-60 % road crop drop accuracy significantly.
- **An average-fusion ensemble is the only reliable gain.** Fusing two cheap nano models
  (640+480) lifts mAP50 to 0.595 — significantly above the baseline — while staying far cheaper
  than a single large model.

### The model

A single-class (pothole) YOLO26-n: ~2.5 M parameters, 5.9 GFLOPs at 640 px, one NMS-free forward pass.

![YOLO26-n architecture: backbone, FPN+PAN neck, NMS-free head](outputs/figures/fig_yolo26n_arch.png)

### Robustness (RQ3)

Accuracy collapses the moment the input leaves clear, in-domain data — heavy rain and the
Korean MWPD domain both roughly halve mAP50. This is the main open risk for deployment.

![mAP50 across rain levels and domains](outputs/figures/fig_robustness.png)

---

## Repository layout

```
configs/            dataset, rain, training and experiment settings (eval.yaml, train.yaml, …)
src/
  data/             download, inspect, tag_weather, convert_rdd/mwpd, split, synth_rain, eda
  train/            training entry point
  eval/             evaluate, ensemble, speed, aggregate, threshold, visualize, baselines
  utils/            shared paths and FLOPs helpers
notebooks/          01 model overview · 02 training · 03 evaluation · 05 from-scratch baseline
outputs/
  runs/<run_id>/    trained weights (best.pt), run_meta.json, args.yaml, results.csv  (from releases)
  eval/             cached predictions and per-run evaluation
  results/          results.csv, ensemble.csv, speed.csv
  tables/           LaTeX/CSV result tables
  figures/          all figures used in the report and slides
slides/             15-minute presentation deck (.pptx) + speaker-note scripts
demos/              rendered dashcam demo clips (raw and with detections overlaid)
submission/         self-contained one-command reproduction package (see below)
```

---

## Environment setup

Python 3.11–3.14 in a fresh virtual environment named `deep_learning`. Install **PyTorch for your
hardware first**, then the rest:

```bash
uv venv --python 3.14 --seed --prompt deep_learning deep_learning
# NVIDIA driver >= 570: cu128 | older driver: cu126 | no GPU / macOS: drop --index-url
uv pip install --python deep_learning/Scripts/python.exe torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python deep_learning/Scripts/python.exe -r requirements.txt   # deep_learning/bin/python on Linux/macOS
```

Or simply `make env TORCH=cu128` (or `cu126` / `cpu`). With plain `pip`, run the same two installs
inside an activated venv. `notebooks/02_phase2_training.ipynb` section 1 diagnoses common install
problems (CPU-only torch, old driver, duplicated `cv2`/`thop`) and prints the fix.

> **Just want to reproduce the results?** Skip all of this and use the
> [`submission/`](#one-command-reproduction) package — it builds its own environment and runs
> everything with one command, CPU is enough.

---

## Datasets

Raw and processed images are **not** in this repository (size and licensing).

| Dataset | Source | License |
|---|---|---|
| RDD2022 | [FigShare 21431547](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547) (`RDD2022_released_through_CRDDC2022.zip`, md5 `b62bd51d2ffcfaa76c60f234f0cc2bb3`) | CC BY 4.0 |
| MWPD | [Mendeley Data, doi:10.17632/s5hx9n2jc3.2](https://data.mendeley.com/datasets/s5hx9n2jc3/2) | CC BY 4.0 |

1. Download the RDD2022 zip into `data/raw/_downloads/rdd2022/`.
2. `make download` fetches MWPD (SHA-256 verified) and verifies and extracts RDD2022.
3. `make data` runs inspect, convert, split, synthetic rain and EDA.

MWPD has no weather labels; the manual normal/rainy and lighting tags live in
`data/processed/mwpd/weather_tags.csv` (`make tag` rebuilds the review page). The split lists under
`data/processed/splits/` are committed so splits can be compared across machines.

---

## Trained weights

Trained weights are not in git. They are attached to GitHub releases, one zip per seed:

| Seed | Release | File | Runs | SHA-256 |
|---|---|---|---|---|
| 42 | [`weights-v1`](https://github.com/queso-gato1355/deep-learning-cse365/releases/tag/weights-v1) | `pothole_weights_s42.zip` (140.6 MB) | 11 | `8255b899e7d824d188ce3e7342e3050e86763aad49b6a05d2b550c1a26fb7373` |
| 43 | [`weights-v1-s43`](https://github.com/queso-gato1355/deep-learning-cse365/releases/tag/weights-v1-s43) | `pothole_weights_s43.zip` (79.6 MB) | 10 | `3677e258d29a2252b014457eb3aca60c4d7247bf3957fd3f7eb32728ac47fe23` |

Each run has `weights/best.pt`, `run_meta.json`, `args.yaml` and `results.csv` under `outputs/runs/`.
RT-DETR (`rtdetr-l`) is an accuracy reference trained with seed 42 only, so seed 43 has one run fewer.

1. Download the zip for the seed you need (or both; they do not overlap).
2. Extract it in the repository root, so files land in `outputs/runs/<run_id>/...`
   (`unzip pothole_weights_s43.zip` or `Expand-Archive pothole_weights_s43.zip -DestinationPath .`).
3. Optionally verify: `sha256sum pothole_weights_s43.zip` / `Get-FileHash pothole_weights_s43.zip`.

The evaluation scripts (`src/eval/`) and `notebooks/03_phase3_evaluation.ipynb` find runs through
`outputs/runs/*/run_meta.json` and load `weights/best.pt` next to each, so **no retraining is needed**.
Base weights (`yolo26n.pt`, `rtdetr-l.pt`, …) are downloaded by Ultralytics on first use.

---

## Running the experiments

With the environment, datasets and weights in place:

```bash
make train          # train every configuration (GPU; skips runs already in outputs/runs/)
make eval           # evaluate + measure speed + aggregate tables + render figures
make speed          # (re)measure GPU/CPU latency and GFLOPs only -> outputs/results/speed.csv
```

`make eval` runs `evaluate -> speed -> aggregate -> visualize` in order, writing
`outputs/results/`, `outputs/tables/` and `outputs/figures/`. The individual stages live under
`src/eval/` (`evaluate.py`, `ensemble.py`, `aggregate.py`, `speed.py`, `visualize.py`); the
notebooks walk through the same pipeline interactively.

---

## One-command reproduction

The [`submission/`](submission/) folder is a **self-contained package** that reproduces every
result — and runs a live detection demo — from **cached predictions and bundled weights**, with a
single command. It creates its own virtual environment, needs no dataset, and **runs on CPU**:

```bash
cd submission
python run.py          # Windows: run.bat   ·   macOS/Linux: ./run.sh
```

It re-scores all 26 runs and the ensembles (numbers match this report), ranks them by PES, renders
the figures, and detects potholes on sample frames with the final model. See
[`submission/README.md`](submission/README.md) (English) or
[`submission/README.ko.md`](submission/README.ko.md) (Korean) for details.

---

## License

Course project. Datasets are under their own licenses (CC BY 4.0, see above); model weights derive
from Ultralytics YOLO (AGPL-3.0).
