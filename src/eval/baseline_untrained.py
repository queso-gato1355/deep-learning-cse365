"""Untrained-model control baseline (the "minimal-learning" reference a reviewer asked for).

This evaluates the *off-the-shelf* COCO-pretrained ``yolo26n`` -- the exact checkpoint our
fine-tuning starts from (``outputs/weights/yolo26n.pt``, 696/708 tensors transferred) -- directly on
the pothole test sets, with **no training on our data at all**. COCO has no ``pothole`` class, so
every box it emits is a COCO object (car, person, ...); scored class-agnostically against pothole
ground truth it measures what the initial model detects *before it learns the task*. It is the floor
that shows the trained model's accuracy is produced by learning rather than inherited: untrained
mAP (approximately zero) versus the fine-tuned anchor's ~0.55.

It reuses :mod:`src.eval.evaluate` end to end (same image lists, same validation-fixed confidence
threshold, same AP/P/R and COCO size-AP code), so the numbers are directly comparable to every row
in ``results.csv``. Rows are written to ``outputs/results/results_baseline.csv`` (next to the
non-learned prior), or into the main ``results.csv`` with ``--into-main``.

Usage:
    python -m src.eval.baseline_untrained                 # all sets, yolo26n COCO weights
    python -m src.eval.baseline_untrained --sets A C --quick
    python -m src.eval.baseline_untrained --weights yolo26s.pt --run-id untrained_yolo26s_coco
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.synth_rain import read_list
from src.eval.evaluate import QUICK_IMAGES, merge_rows, predict_set, score, size_ap
from src.utils.common import base_parser, load_config, project_path, setup_logging

log = logging.getLogger("baseline_untrained")


def resolve_weights(name: str) -> str:
    """Return a usable path for ``name``, preferring ``outputs/weights/`` then the raw name.

    Args:
        name: Weights file, e.g. ``yolo26n.pt`` or an absolute path.

    Returns:
        A path string (``outputs/weights/<name>`` if that exists, the given path if that exists,
        otherwise the bare name so Ultralytics can fetch it).
    """
    local = project_path("outputs/weights") / name
    if local.exists():
        return str(local)
    if Path(name).exists():
        return str(Path(name))
    return name


def evaluate_untrained(
    weights: str, run_id: str, ecfg: dict, sets: list[str], quick: bool, imgsz: int
) -> list[dict[str, Any]]:
    """Evaluate an untrained (not fine-tuned) model on the val list and the requested test sets.

    Args:
        weights: Model weights (off-the-shelf, never fine-tuned on our data).
        run_id: Identifier written to the results CSV.
        ecfg: Eval config (``configs/eval.yaml``).
        sets: Test-set ids.
        quick: Use only the first images of each list.
        imgsz: Inference size.

    Returns:
        One result row per test set (FP32), matching the ``results.csv`` schema.
    """
    from ultralytics import YOLO

    model = YOLO(resolve_weights(weights))
    pcfg = ecfg["predict"]

    def imgs(rel: str) -> list[Path]:
        lst = read_list(project_path(rel))
        return lst[:QUICK_IMAGES] if quick else lst

    val = predict_set(model, imgs(ecfg["val_list"]), imgsz, None, False, pcfg)
    thr = score(val, None)["conf_thr"]
    log.info("[%s] validation-fixed confidence threshold %.4f", run_id, thr)
    base = {
        "run_id": run_id,
        "exp": "untrained",
        "model": run_id.replace("untrained_", "").replace("_coco", "") + "-untrained",
        "data_key": "rdd",
        "imgsz": imgsz,
        "seed": None,
        "teacher_run": None,
        "tag": None,
        "config": run_id,
        "params_M": None,
        "gflops_train_input": None,
        "conf_thr": thr,
    }
    rows = []
    for s in sets:
        p = predict_set(model, imgs(ecfg["testsets"][s]), imgsz, None, False, pcfg)
        m = score(p, thr) | size_ap(p)
        rows.append(base | {"testset": s, "precision": "fp32"} | m)
        log.info(
            "[%s] %-3s  mAP50 %.4f  mAP50-95 %.4f  R %.4f  (n_pred %d)",
            run_id,
            s,
            m["mAP50"],
            m["mAP50_95"],
            m["R"],
            m["n_pred"],
        )
    return rows


def main() -> None:
    """CLI entry point."""
    parser = base_parser(__doc__ or "")
    parser.add_argument("--weights", default="yolo26n.pt", help="Off-the-shelf weights to evaluate")
    parser.add_argument("--run-id", default="untrained_yolo26n_coco", help="Row id in the CSV")
    parser.add_argument("--sets", nargs="+", help="Only these test sets (default: all)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference size")
    parser.add_argument("--into-main", action="store_true", help="Write to results.csv")
    args = parser.parse_args()
    setup_logging("baseline_untrained")
    ecfg = load_config("eval")
    sets = args.sets or list(ecfg["testsets"])
    log.info("Untrained baseline '%s' (%s) on sets: %s", args.run_id, args.weights, ", ".join(sets))
    if args.dry_run:
        return
    rows = evaluate_untrained(args.weights, args.run_id, ecfg, sets, args.quick, args.imgsz)
    out = project_path(ecfg["paths"]["results"])
    if not args.into_main:
        out = out.with_name("results_baseline.csv")
    merge_rows(out, pd.DataFrame(rows))


if __name__ == "__main__":
    main()
