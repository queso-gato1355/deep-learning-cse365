"""Non-learned lower-bound baseline: a dataset-prior "detector".

This has no network and no training. It fits a prior on the TRAIN-split pothole boxes and then
emits the *same* set of boxes on every test image, so it measures what the location/size prior
alone buys before any image content is read. It is the floor the trained models must clear: if a
model barely beats this, its mAP is coming from the data prior, not from seeing the road.

How it works:
    1. Read every TRAIN box as a normalised ``(cx, cy, w, h)`` vector (image-size independent).
    2. Cluster them into ``K`` boxes with k-means (``--k 1`` gives the single mean box). Each
       cluster's confidence is its share of the training boxes, scaled so the largest is ~1.0,
       so the K boxes carry distinct descending scores and trace a real precision-recall curve.
    3. On each test image, place those K boxes (scaled to the image's own height/width) and score
       them with the SAME matcher, AP code and val-fixed F1 threshold as ``src/eval/evaluate.py``.

Cost is reported as zero params / zero GFLOPs, so the baseline sits at the far left of the
accuracy-vs-cost (Pareto) view. Results go to ``outputs/results/results_baseline.csv`` by default
(the main ``results.csv`` and every table/figure built from it stay unchanged), mirroring how
tagged experiments are kept apart; pass ``--into-main`` to append into ``results.csv`` instead.

Usage:
    python -m src.eval.baseline_prior                 # K=20, all test sets
    python -m src.eval.baseline_prior --k 1           # single mean-box floor
    python -m src.eval.baseline_prior --sets A C      # only these sets
    python -m src.eval.baseline_prior --quick         # first 50 images per set (pipeline check)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.synth_rain import read_list
from src.eval.evaluate import (
    QUICK_IMAGES,
    label_path,
    merge_rows,
    read_gt,
    score,
    size_ap,
)
from src.utils.common import base_parser, imread, load_config, project_path, setup_logging

log = logging.getLogger("baseline_prior")


def train_boxes_norm(list_rel: str) -> np.ndarray:
    """Collect every TRAIN box as a normalised ``(cx, cy, w, h)`` row.

    Args:
        list_rel: Project-relative path of the train image list.

    Returns:
        ``(n, 4)`` float array in ``[0, 1]`` coordinates (one row per ground-truth box).
    """
    boxes = []
    for img in read_list(project_path(list_rel)):
        lab = label_path(img)
        if not lab.exists():
            continue
        for r in lab.read_text(encoding="utf-8").splitlines():
            parts = r.split()
            if len(parts) >= 5:
                boxes.append([float(v) for v in parts[1:5]])
    if not boxes:
        raise RuntimeError(f"No training boxes found under {list_rel}")
    return np.asarray(boxes, np.float32)


def kmeans(x: np.ndarray, k: int, seed: int, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Tiny numpy k-means with k-means++ seeding (dependency-free, deterministic for a seed).

    Args:
        x: ``(n, d)`` data.
        k: Number of clusters (clamped to ``n``).
        seed: RNG seed for reproducibility.
        iters: Maximum Lloyd iterations.

    Returns:
        ``centers`` ``(k, d)`` and ``weight`` ``(k,)`` fraction of points per cluster.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    k = min(k, n)
    # k-means++ initialisation.
    centers = x[rng.integers(n)][None].copy()
    for _ in range(1, k):
        d2 = ((x[:, None] - centers[None]) ** 2).sum(2).min(1)
        probs = d2 / max(d2.sum(), 1e-12)
        centers = np.vstack([centers, x[rng.choice(n, p=probs)]])
    labels = np.zeros(n, int)
    for _ in range(iters):
        new = ((x[:, None] - centers[None]) ** 2).sum(2).argmin(1)
        if (new == labels).all():
            break
        labels = new
        for j in range(k):
            m = labels == j
            if m.any():
                centers[j] = x[m].mean(0)
    weight = np.array([(labels == j).mean() for j in range(k)], np.float32)
    order = np.argsort(-weight)  # most frequent box first
    return centers[order], weight[order]


def prior_predictions(
    centers: np.ndarray, conf: np.ndarray, images: list[Path]
) -> dict[str, np.ndarray]:
    """Emit the prior boxes on every image and read ground truth, in ``evaluate.py``'s array format.

    Args:
        centers: ``(k, 4)`` normalised ``(cx, cy, w, h)`` prior boxes.
        conf: ``(k,)`` confidence per prior box.
        images: Image paths.

    Returns:
        Flat arrays ``pred_img, pred_box, pred_conf, gt_img, gt_box, hw`` (same keys as
        :func:`src.eval.evaluate.predict_set`), so :func:`score` and :func:`size_ap` apply directly.
    """
    k = len(centers)
    out: dict[str, list] = {k_: [] for k_ in ("pred_img", "pred_box", "pred_conf", "gt_img", "gt_box")}
    hw = []
    for i, p in enumerate(tqdm(images, desc="prior", leave=False)):
        im = imread(p)
        h, w = im.shape[:2]
        hw.append((h, w))
        gt = read_gt(p, h, w)
        out["gt_img"].append(np.full(len(gt), i, np.int32))
        out["gt_box"].append(gt)
        cx, cy, bw, bh = (centers[:, 0] * w, centers[:, 1] * h, centers[:, 2] * w, centers[:, 3] * h)
        box = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1).astype(np.float32)
        out["pred_img"].append(np.full(k, i, np.int32))
        out["pred_box"].append(box)
        out["pred_conf"].append(conf.astype(np.float32))
    arrs = {key: np.concatenate(v) if v else np.zeros(0) for key, v in out.items()}
    arrs["pred_box"] = arrs["pred_box"].reshape(-1, 4)
    arrs["gt_box"] = arrs["gt_box"].reshape(-1, 4)
    arrs["hw"] = np.array(hw, np.int32)
    return arrs


def main() -> None:
    """CLI entry point."""
    parser = base_parser(__doc__ or "")
    parser.add_argument("--k", type=int, default=20, help="Number of prior boxes (--k 1 = mean box)")
    parser.add_argument("--seed", type=int, default=42, help="k-means seed (reported in the row)")
    parser.add_argument("--sets", nargs="+", help="Only these test sets (default: all)")
    parser.add_argument("--into-main", action="store_true", help="Append to results.csv, not results_baseline.csv")
    args = parser.parse_args()
    setup_logging("baseline_prior")
    ecfg = load_config("eval")
    sets = args.sets or list(ecfg["testsets"])
    run_id = f"prior_kmeans{args.k}"

    centers, weight = kmeans(train_boxes_norm("data/processed/splits/rdd_train.txt"), args.k, args.seed)
    conf = weight / weight.max()  # largest prior box ~1.0, rest descending -> real PR curve
    log.info("Fitted %d prior boxes (top weight %.3f) from the train split", len(centers), weight.max())

    def imgs(rel: str) -> list[Path]:
        lst = read_list(project_path(rel))
        return lst[:QUICK_IMAGES] if args.quick else lst

    if args.dry_run:
        for j, (c, w) in enumerate(zip(centers, weight, strict=True)):
            log.info("  box %2d  cx=%.2f cy=%.2f w=%.3f h=%.3f  weight=%.3f", j, *c, w)
        return

    # Fix the confidence threshold on the val list, exactly as evaluate.py does for trained runs.
    thr = score(prior_predictions(centers, conf, imgs(ecfg["val_list"])), None)["conf_thr"]
    base = {
        "run_id": run_id, "exp": "BASE", "model": "prior", "data_key": "rdd", "imgsz": 0,
        "seed": args.seed, "teacher_run": None, "tag": None, "config": run_id,
        "params_M": 0.0, "gflops_train_input": 0.0, "conf_thr": thr,
    }
    rows = []
    for s in sets:
        p = prior_predictions(centers, conf, imgs(ecfg["testsets"][s]))
        m = score(p, thr) | size_ap(p)
        rows.append(base | {"testset": s, "precision": "fp32"} | m)
        log.info("[%s] %-3s  mAP50 %.3f  mAP50-95 %.3f  R %.3f  F1 %.3f", run_id, s, m["mAP50"], m["mAP50_95"], m["R"], m["F1"])

    out = project_path(ecfg["paths"]["results"])
    if not args.into_main:
        out = out.with_name(out.stem + "_baseline.csv")
    merge_rows(out, pd.DataFrame(rows))


if __name__ == "__main__":
    main()
