"""Slide 34 candidate-comparison figure: the final-selection ladder on the same 8 RDD val scenes.

Rows are the models the conclusion compares, in efficiency order:

    1. yolo26n (base, 640)          single run
    2. yolo26n 640+480 ensemble     the PES winner  (avg fusion)
    3. yolo26n 480+320 ensemble     the cheaper ensemble (avg fusion)
    4. yolo26n @480                 single run
    5. yolo26n @320                 single run

Columns are eight fixed RDD val scenes (same stems the earlier grid used). Boxes come from the
predictions ``evaluate.py`` cached on the val list (``outputs/eval/preds/{run}/val.npz``), so no GPU
inference is needed and the numbers match the tables:

* a single run's boxes are taken at its val-fixed confidence threshold (``score(val, None)``);
* an ensemble's boxes are the ``avg``-rule weighted-boxes fusion of its two members (same
  ``ensemble.iou`` / ``max_det`` as ``src/eval/ensemble.py``), thresholded at the fused val F1 peak.

Every member is one seed (s42), so the whole ladder is one coherent replicate, matching the earlier
base / @480 / @320 rows. Ground truth (yellow) is drawn per scene; predictions are red; each cell is
titled with its kept-box count. Tiles are the 640x640 letterboxed network input.

Output (overwrites the stale grid): ``outputs/figures/fig_qual_models_grid.{png,pdf}``.

Usage:
    python report/build_qual_models_grid.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.synth_rain import read_list  # noqa: E402
from src.eval.ensemble import fuse  # noqa: E402
from src.eval.evaluate import read_gt, score  # noqa: E402
from src.eval.visualize import RED, YELLOW, draw_boxes, letterbox, to_square  # noqa: E402
from src.utils.common import imread, load_config, project_path  # noqa: E402

SIZE = 640

# Eight fixed RDD val scenes (same stems as the earlier efficiency-ladder grid).
STEMS = [
    "Czech_002147",
    "Czech_002541",
    "India_000517",
    "India_001854",
    "Japan_000064",
    "Japan_000074",
    "Norway_003140",
    "Norway_006815",
]

# Rows: (label, kind, members). One seed (s42) throughout.
ROWS = [
    ("yolo26n (base, 640)", "single", ["yolo26n_rdd_640_s42"]),
    ("yolo26n 640+480\nensemble (avg)", "ens", ["yolo26n_rdd_640_s42", "yolo26n_rdd_480_s42"]),
    ("yolo26n 480+320\nensemble (avg)", "ens", ["yolo26n_rdd_480_s42", "yolo26n_rdd_320_s42"]),
    ("yolo26n @480", "single", ["yolo26n_rdd_480_s42"]),
    ("yolo26n @320", "single", ["yolo26n_rdd_320_s42"]),
]


def row_preds(kind: str, members: list[str], preds_dir: Path, iou: float, max_det: int):
    """Return (prediction arrays, val-fixed confidence threshold) for one row.

    A single run loads its own cached val predictions; an ensemble fuses its members'
    cached val predictions with the project's avg rule before thresholding.
    """
    if kind == "single":
        p = dict(np.load(preds_dir / members[0] / "val.npz"))
    else:
        parts = [dict(np.load(preds_dir / m / "val.npz")) for m in members]
        p = fuse(parts, iou, max_det, ["avg"])["avg"]
    return p, score(p, None)["conf_thr"]


def main() -> None:
    ecfg = load_config("eval")
    preds_dir = project_path(ecfg["paths"]["preds"])
    iou, max_det = ecfg["ensemble"]["iou"], ecfg["ensemble"]["max_det"]

    # Map the eight stems to their position in the val list, and keep the image paths.
    val = read_list(project_path(ecfg["val_list"]))
    idx_of = {p.stem: i for i, p in enumerate(val)}
    missing = [s for s in STEMS if s not in idx_of]
    if missing:
        raise SystemExit(f"stems not in val list: {missing}")
    scenes = [(idx_of[s], val[idx_of[s]]) for s in STEMS]

    # Per-scene letterboxed tile and ground truth (constant across rows).
    tiles, gts, gt_counts = [], [], []
    for _, path in scenes:
        im = imread(path)
        h, w = im.shape[:2]
        sq, r, px, py = letterbox(im, SIZE)
        gt = read_gt(path, h, w)
        tiles.append((sq, r, px, py))
        gts.append(gt)
        gt_counts.append(len(gt))

    # Predictions per row.
    rows = [(lbl, *row_preds(kind, mem, preds_dir, iou, max_det)) for lbl, kind, mem in ROWS]

    nr, nc = len(ROWS), len(STEMS)
    fig, axes = plt.subplots(nr, nc, figsize=(2.05 * nc, 2.15 * nr), squeeze=False)
    for r_i, (label, p, thr) in enumerate(rows):
        for c_i, (idx, _path) in enumerate(scenes):
            ax = axes[r_i][c_i]
            sq, r, px, py = tiles[c_i]
            ax.imshow(sq[:, :, ::-1])  # BGR -> RGB
            ax.set_xlim(0, SIZE)
            ax.set_ylim(SIZE, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

            sel = (p["pred_img"] == idx) & (p["pred_conf"] >= thr)
            pb = p["pred_box"][sel]
            draw_boxes(ax, to_square(gts[c_i], 0, r, px, py), YELLOW, 1.8)
            draw_boxes(ax, to_square(pb, 0, r, px, py), RED, 1.8)
            ax.set_title(f"{len(pb)} det", fontsize=8, color="0.3", pad=3)

            if c_i == 0:
                ax.set_ylabel(label, fontsize=11, fontweight="bold", rotation=90, labelpad=8)
            if r_i == 0:
                ax.text(
                    0.5,
                    1.28,
                    STEMS[c_i],
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    fontweight="bold",
                )
                ax.text(
                    0.5,
                    1.18,
                    f"GT: {gt_counts[c_i]} pothole(s)",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#d08900",
                )

    fig.suptitle(
        "Final-selection candidates on the same RDD val scenes "
        "(each run at its val-fixed confidence threshold)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    handles = [
        plt.Line2D([], [], color=YELLOW, lw=3, label="Ground truth"),
        plt.Line2D([], [], color=RED, lw=3, label="Model prediction"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        fontsize=12,
        frameon=False,
        bbox_to_anchor=(0.5, -0.005),
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.94))

    out = project_path(ecfg["paths"]["figures"]) / "fig_qual_models_grid"
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", out.with_suffix(".png"), "and", out.with_suffix(".pdf"))
    for lbl, _p, thr in rows:
        print(f"  thr {thr:.3f}  {lbl.replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
