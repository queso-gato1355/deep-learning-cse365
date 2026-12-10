# Lightweight Pothole Detection — Reproducible Submission

Run **one command** to reproduce every experiment in our study and see the final
model detect potholes live. No retraining, no dataset download, **CPU is enough**.

```bash
python run.py
```

On Windows you can double-click **`run.bat`**; on macOS/Linux use **`./run.sh`**.

---

## What this does

The command creates an isolated virtual environment, installs the pinned
dependencies, and then:

1. **Re-scores every experiment from cached model predictions** — all 26 trained
   runs × 6 test sets, plus the cost-matched ensembles. The scoring code is the
   exact code used in the study, so the numbers match our report and slides.
2. **Builds the result tables** — accuracy on the clear test set, the efficiency
   (cost vs accuracy) table, the rain/domain robustness table, and the ensemble
   comparison.
3. **Ranks every candidate** with our **Pothole Efficiency Score (PES)**.
4. **Renders the figures** — accuracy-vs-cost Pareto fronts and the robustness
   curves.
5. **Runs a live detection demo** — loads the final model's weights and detects
   potholes on bundled sample frames, saving annotated images; it also copies the
   combined dashcam demo video.

Everything it writes lands in **`report_out/`**.

> **Why "from cached predictions"?** Re-running the full inference needs the
> multi-gigabyte datasets and a GPU. The predictions each trained model produced
> are bundled instead (`outputs/eval/preds/`), so the whole study re-scores in
> minutes on any laptop, and the results are identical. The trained **weights are
> also bundled** (`outputs/runs/*/weights/best.pt`) and are used for the live demo.

---

## Requirements

- **Python 3.10 or newer** on your PATH (`python --version`).
- About **1 GB free disk** (the `.venv` with PyTorch).
- **Internet access on the first run only**, to install the Python packages.
- A GPU is optional. If a CUDA GPU is present it is used automatically; otherwise
  everything runs on CPU.

No system packages are modified — all dependencies go into the local `.venv`.

---

## How to run

```bash
# Full reproduction + live demo (recommended)
python run.py

# Tables, ranking and figures only (skip the live inference demo)
python run.py --no-demo

# Use the current Python instead of creating .venv (deps already installed)
python run.py --no-venv
```

Windows: `run.bat`  ·  macOS/Linux: `./run.sh` (same arguments).

First run takes a few minutes (downloading PyTorch). Later runs take under a minute.

---

## What you get (`report_out/`)

```
report_out/
├── SUMMARY.txt                     full console log of the run
├── tables/
│   ├── accuracy_A.csv              accuracy on the clear test set (A)
│   ├── efficiency.csv              params / GFLOPs / latency next to accuracy
│   ├── robustness.csv              mAP50 per domain + relative drops
│   ├── ensembles.csv               cost-matched ensembles vs single baselines
│   └── pes_ranking.csv             every candidate ranked by the efficiency score
├── figures/
│   ├── fig_accuracy_vs_cost.png    Pareto fronts (mAP50 vs GFLOPs and CPU time)
│   ├── fig_robustness.png          accuracy across rain levels and domains
│   └── fig_demo_detections.png     final model's detections on sample frames
└── demo/
    ├── <frame>_detected.jpg        per-frame detections (yellow = truth, red = prediction)
    └── demo_combined.mp4           combined dashcam demo (USA, Korea day, Korea night rain)
```

---

## The efficiency score (PES)

We rank models with a single **efficiency-first** number:

```
PES = 0.50 · accuracy  +  0.25 · GFLOPs  +  0.25 · CPU latency
```

- *accuracy* = mAP50 on the clear test set (higher is better),
- *GFLOPs* and *CPU latency* are **inverted** (cheaper is better),
- each axis is min-max normalised across all candidates, so the score is relative.

Accuracy carries half the weight; compute and latency together carry the other
half. The winner is the model with the best accuracy-for-its-cost, not simply the
most accurate one.

---

## Project layout

```
.
├── run.py / run.bat / run.sh     one-command entry point (creates .venv)
├── requirements.txt              pinned dependencies
├── pothole/                      the reproduction package
│   ├── scoring.py                mAP / P-R-F1 / size-AP and ensemble fusion (from the study)
│   ├── tables.py                 accuracy / efficiency / robustness / ensemble tables + PES
│   ├── rescore.py                rebuild results from the cached predictions
│   ├── figures.py                Pareto and robustness figures
│   ├── demo.py                   live detection with the final model
│   ├── report.py                 clean console output
│   └── pipeline.py               orchestrates all steps
├── configs/eval.yaml             test sets, ensembles, scoring settings
├── assets/
│   ├── samples/                  sample frames + labels for the live demo
│   └── demo/demo_combined.mp4    pre-rendered dashcam demo
└── outputs/
    ├── eval/preds/<run>/*.npz    cached predictions (used to re-score)
    ├── runs/<run>/weights/best.pt  trained weights (used for the live demo)
    └── results/speed.csv         measured latency / GFLOPs
```

---

## Troubleshooting

- **`python` not found** — install Python 3.10+ and make sure it is on your PATH,
  or try `python3 run.py`.
- **First run fails while installing packages** — check your internet connection
  and re-run `python run.py`; the environment is reused once created.
- **No GPU / slow demo** — this is expected on a laptop; the demo still runs on
  CPU. Use `python run.py --no-demo` to skip it and get the tables and figures.
- **`pycocotools` build issues** — the by-size AP columns will be blank but every
  other result (mAP50, mAP50-95, P/R/F1, the ranking and figures) is unaffected.

A Korean version of this guide is in **`README.ko.md`**.
