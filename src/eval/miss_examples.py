"""Example crops of potholes that every model misses, next to ones that every model finds.

``common_misses.py`` counts how many models find each pothole. This script looks at the potholes
found by no model and asks *why*, using every model's cached predictions (IoU against the missed
ground-truth box, at any confidence):

- ``merged``       a model has a confident box (conf >= its threshold) with IoU >= 0.5, but that box
                   was already matched to a neighbouring pothole (adjacent or merged potholes).
- ``low_conf``     a model has a box with IoU >= 0.5 whose confidence is below its threshold but
                   at least ``--near`` times it: seen, but not trusted (a lower threshold may
                   recover it).
- ``mislocalized`` a model has a confident box with 0.1 <= IoU < 0.5: something was found there,
                   but the box does not match the label (ambiguous extent or a shifted box).
- ``no_detection`` none of the above: no model sees anything there.

The first matching cause is used, in this order. Crops are sampled at random (fixed seed),
stratified by COCO size, so the examples are not hand-picked. Found-by-all potholes are the
contrast group. Note: the two road-crop models never see the top 40% of a frame, so far-away
potholes cannot be "found by all"; the contrast group is biased towards the lower part of the
frame.

Uses the predictions cached by ``evaluate.py`` (``outputs/eval/preds``), so no GPU is needed.
Writes, per test set:
    ``outputs/tables/tab_missed_by_all_{set}_s{seed}.csv`` (one row per missed-by-all pothole, with
    an empty ``note`` column for manual tags) and
    ``outputs/figures/fig_missed_by_all_{set}_s{seed}.{png,pdf}``,
plus ``outputs/tables/tab_miss_causes_s{seed}.csv`` (cause counts per test set and size).

Usage:
    python -m src.eval.miss_examples                    # seed 42, test sets A and C
    python -m src.eval.miss_examples --sets A --n 18
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.synth_rain import read_list
from src.eval.common_misses import SIZES, found_mask
from src.eval.evaluate import QUICK_IMAGES, box_iou
from src.eval.visualize import GREEN, RED, YELLOW, draw_boxes
from src.utils.common import base_parser, imread, load_config, project_path, setup_logging

log = logging.getLogger("miss_examples")
CAUSES = ["merged", "low_conf", "mislocalized", "no_detection"]
CAUSE_TEXT = {
    "merged": "box taken by neighbour",
    "low_conf": "seen, low confidence",
    "mislocalized": "box misplaced",
    "no_detection": "nothing detected",
}
MIN_IOU = 0.1  # lower IoU bound for "mislocalized"
TILE = 256  # crop tile side (pixels)
CONTEXT = 3.0  # crop side = CONTEXT x the longer box side
MIN_CROP = 96  # minimum crop side in original pixels (tiny boxes still get some context)


def size_class(gt_box: np.ndarray) -> np.ndarray:
    """COCO size class of each box (area in original-image pixels).

    Args:
        gt_box: ``(n, 4)`` ``xyxy`` boxes.

    Returns:
        ``(n,)`` array of ``small``/``medium``/``large``.
    """
    area = (gt_box[:, 2:] - gt_box[:, :2]).prod(1)
    out = np.empty(len(area), object)
    for k, (lo, hi) in SIZES.items():
        out[(area >= lo) & (area < hi)] = k
    return out


def evidence(p: dict[str, np.ndarray], conf_thr: float) -> dict[str, np.ndarray]:
    """Per ground-truth box, the best evidence one model has near it (not one-to-one matched).

    Args:
        p: Cached arrays of one run and test set.
        conf_thr: The run's confidence threshold.

    Returns:
        ``iou_conf``: highest IoU of a confident box; ``box_conf``: that box (``xyxy``);
        ``conf_ratio``: highest confidence / threshold among boxes with IoU >= 0.5.
    """
    n = len(p["gt_box"])
    iou_conf, ratio = np.zeros(n, np.float32), np.zeros(n, np.float32)
    box = np.full((n, 4), np.nan, np.float32)
    for i in np.unique(p["gt_img"]):
        gi = np.flatnonzero(p["gt_img"] == i)
        pi = np.flatnonzero(p["pred_img"] == i)
        if len(pi) == 0:
            continue
        iou = box_iou(p["gt_box"][gi], p["pred_box"][pi])
        conf = p["pred_conf"][pi]
        sure = np.where(conf >= conf_thr, iou, 0)
        j = sure.argmax(1)
        iou_conf[gi] = sure[np.arange(len(gi)), j]
        box[gi] = p["pred_box"][pi][j]
        ratio[gi] = np.where(iou >= 0.5, conf, 0).max(1) / conf_thr
    box[iou_conf == 0] = np.nan
    return {"iou_conf": iou_conf, "box_conf": box, "conf_ratio": ratio}


def cause(iou_conf: np.ndarray, conf_ratio: np.ndarray, near: float) -> np.ndarray:
    """Assign the first matching cause (see module docstring) to each missed pothole.

    Args:
        iou_conf: Best confident-box IoU over all models.
        conf_ratio: Best confidence / threshold at IoU >= 0.5 over all models.
        near: Lowest ratio still counted as ``low_conf``.

    Returns:
        Cause per pothole.
    """
    return np.select(
        [iou_conf >= 0.5, conf_ratio >= near, iou_conf >= MIN_IOU],
        CAUSES[:3],
        default=CAUSES[3],
    )


def collect(res: pd.DataFrame, preds: Path, s: str, near: float) -> pd.DataFrame | None:
    """One row per ground-truth pothole of test set ``s`` with the evidence of every model.

    Args:
        res: ``results.csv`` rows of one seed (fp32).
        preds: Prediction cache root.
        s: Test-set id.
        near: Lowest confidence/threshold ratio counted as ``low_conf``.

    Returns:
        Pothole table, or ``None`` with fewer than two cached runs.
    """
    gt, gt_img, n_found, models = None, None, None, []
    best_iou, best_ratio, best_box, best_model = None, None, None, None
    for _, r in res[res["testset"] == s].sort_values("config").iterrows():
        f = preds / r["run_id"] / f"{s}.npz"
        if not f.exists():
            log.warning("[%s] %s: no cached predictions - skipped", r["run_id"], s)
            continue
        p = dict(np.load(f))
        if gt is None:
            gt, gt_img = p["gt_box"], p["gt_img"]
            n_found = np.zeros(len(gt), int)
            best_iou, best_ratio = np.zeros(len(gt)), np.zeros(len(gt))
            best_box = np.full((len(gt), 4), np.nan, np.float32)
            best_model = np.full(len(gt), "", object)
        elif not np.array_equal(gt, p["gt_box"]):
            raise ValueError(f"{f}: ground truth differs from the other runs; re-run evaluate")
        n_found += found_mask(p, r["conf_thr"])
        e = evidence(p, r["conf_thr"])
        better = e["iou_conf"] > best_iou
        best_iou[better], best_box[better] = e["iou_conf"][better], e["box_conf"][better]
        best_model[better] = r["config"]
        best_ratio = np.maximum(best_ratio, e["conf_ratio"])
        models.append(r["config"])
    if len(models) < 2:
        log.warning("%s: fewer than two runs with predictions - skipped", s)
        return None
    df = pd.DataFrame(
        {
            "testset": s,
            "img_idx": gt_img,
            "x1": gt[:, 0],
            "y1": gt[:, 1],
            "x2": gt[:, 2],
            "y2": gt[:, 3],
            "w": gt[:, 2] - gt[:, 0],
            "h": gt[:, 3] - gt[:, 1],
            "size": size_class(gt),
            "models": len(models),
            "n_found": n_found,
            "best_iou_confident": best_iou.round(3),
            "best_conf_ratio_iou50": best_ratio.round(3),
            "best_model": best_model,
        }
    )
    df[["px1", "py1", "px2", "py2"]] = best_box
    df["cause"] = np.where(n_found == 0, cause(best_iou, best_ratio, near), "")
    return df


def sample(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Draw ``n`` rows, as evenly as possible across sizes; short sizes are filled from the rest.

    Args:
        df: Candidate potholes.
        n: Number to draw.
        rng: Random generator.

    Returns:
        Drawn rows, ordered small -> large.
    """
    per = n // len(SIZES)
    picks = []
    for k in SIZES:
        idx = df.index[df["size"] == k].to_numpy()
        picks += list(rng.choice(idx, min(per, len(idx)), replace=False))
    rest = df.index.difference(picks).to_numpy()
    picks += list(rng.choice(rest, min(n - len(picks), len(rest)), replace=False))
    order = {k: i for i, k in enumerate(SIZES)}
    out = df.loc[picks]
    return out.assign(_o=out["size"].map(order)).sort_values(["_o", "w"]).drop(columns="_o")


def crop_tile(im: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Square crop around a box with context, resized to ``TILE``.

    Args:
        im: BGR image.
        box: ``xyxy`` box.

    Returns:
        Tile, scale, crop x0, crop y0 (to map boxes into the tile).
    """
    h, w = im.shape[:2]
    side = int(min(max(CONTEXT * max(box[2] - box[0], box[3] - box[1]), MIN_CROP), h, w))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(np.clip(cx - side / 2, 0, w - side))
    y0 = int(np.clip(cy - side / 2, 0, h - side))
    crop = im[y0 : y0 + side, x0 : x0 + side]
    interp = cv2.INTER_CUBIC if side < TILE else cv2.INTER_AREA
    return cv2.resize(crop, (TILE, TILE), interpolation=interp), TILE / side, x0, y0


def fig_examples(
    missed: pd.DataFrame, found: pd.DataFrame, images: list[Path], title: str, cols: int
) -> plt.Figure:
    """Crop grid: missed-by-all potholes on top, found-by-all below.

    Args:
        missed: Missed-by-all rows to show.
        found: Found-by-all rows to show.
        images: Test-set image paths (indexed by ``img_idx``).
        title: Figure title.
        cols: Tiles per row.

    Returns:
        Figure.
    """
    groups = [("Missed by all", missed), ("Found by all", found)]
    rows = [(g, d.iloc[i : i + cols]) for g, d in groups for i in range(0, max(len(d), 1), cols)]
    fig, axes = plt.subplots(len(rows), cols, figsize=(1.6 * cols, 1.85 * len(rows) + 0.4))
    axes = np.atleast_2d(axes)
    cache: dict[int, np.ndarray] = {}
    for (group, part), ax_row in zip(rows, axes, strict=True):
        ax_row[0].text(
            -0.08,
            0.5,
            group,
            transform=ax_row[0].transAxes,
            rotation=90,
            ha="right",
            va="center",
            fontsize=8,
            weight="bold",
        )
        for ax in ax_row:
            ax.axis("off")
        for ax, (_, r) in zip(ax_row, part.iterrows(), strict=False):
            i = int(r["img_idx"])
            if i not in cache:
                cache[i] = imread(images[i])
            box = r[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
            tile, s, x0, y0 = crop_tile(cache[i], box)
            shift = np.array([x0, y0, x0, y0], np.float32)
            ax.imshow(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            ax.set_xlim(0, TILE)
            ax.set_ylim(TILE, 0)
            if r["n_found"] == 0:
                pred = r[["px1", "py1", "px2", "py2"]].to_numpy(np.float32)
                if not np.isnan(pred).any():
                    draw_boxes(ax, ((pred - shift) * s)[None], RED, 1.0)
                draw_boxes(ax, ((box - shift) * s)[None], YELLOW, 1.4, "--")
                text = CAUSE_TEXT[r["cause"]]
            else:
                draw_boxes(ax, ((box - shift) * s)[None], GREEN, 1.4)
                text = f"found by {r['n_found']}/{r['models']}"
            ax.set_title(f"{r['size']} {r['w']:.0f}x{r['h']:.0f}px\n{text}", fontsize=6)
    fig.suptitle(
        f"{title}\nyellow dashed = missed label, red = closest confident box of any model, "
        "green = found label",
        fontsize=8,
    )
    fig.tight_layout()
    return fig


def cause_table(df: pd.DataFrame) -> pd.DataFrame:
    """Count missed-by-all potholes per cause, for all sizes and per size.

    Args:
        df: Pothole rows of one test set.

    Returns:
        One row per size group with counts and percentages per cause.
    """
    miss = df[df["n_found"] == 0]
    rows = []
    for size in ["all", *SIZES]:
        g = miss if size == "all" else miss[miss["size"] == size]
        if len(g) == 0:
            continue
        row = {"testset": df["testset"].iloc[0], "size": size, "missed_by_all": len(g)}
        for c in CAUSES:
            k = int((g["cause"] == c).sum())
            row |= {c: k, f"{c}_pct": round(100 * k / len(g), 1)}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """CLI entry point."""
    parser = base_parser(__doc__ or "")
    parser.add_argument("--seed", type=int, default=42, help="Compare the runs of this seed")
    parser.add_argument("--sets", nargs="+", default=["A", "C"], help="Test sets")
    parser.add_argument("--n", type=int, default=12, help="Examples per group (missed / found)")
    parser.add_argument("--cols", type=int, default=6, help="Tiles per figure row")
    parser.add_argument(
        "--near", type=float, default=0.5, help="Lowest conf/threshold ratio for low_conf"
    )
    args = parser.parse_args()
    setup_logging("miss_examples")
    ecfg = load_config("eval")
    sfx = "_quick" if args.quick else ""
    res_f = project_path(ecfg["paths"]["results"])
    res = pd.read_csv(res_f.with_name(res_f.stem + sfx + ".csv"))
    res = res[(res["seed"] == args.seed) & (res["precision"] == "fp32")]
    preds = project_path(ecfg["paths"]["preds"] + sfx)
    tables, figs = project_path(ecfg["paths"]["tables"]), project_path(ecfg["paths"]["figures"])
    summary = []
    for s in args.sets:
        tab_f = tables / f"tab_missed_by_all_{s}_s{args.seed}{sfx}.csv"
        fig_f = figs / f"fig_missed_by_all_{s}_s{args.seed}{sfx}"
        df = collect(res, preds, s, args.near)
        if df is None:
            continue
        causes = cause_table(df)
        summary.append(causes)
        log.info("%s, seed %d:\n%s", s, args.seed, causes.to_string(index=False))
        if args.dry_run:
            continue
        images = read_list(project_path(ecfg["testsets"][s]))
        images = images[:QUICK_IMAGES] if args.quick else images
        df.insert(2, "image", [images[i].name for i in df["img_idx"]])
        if tab_f.exists() and not args.force:
            log.info("%s exists - kept (use --force to overwrite)", tab_f)
        else:
            out = df[df["n_found"] == 0].drop(columns=["px1", "py1", "px2", "py2"])
            coords = ["x1", "y1", "x2", "y2", "w", "h"]
            out = out.assign(note="")
            out[coords] = out[coords].round(1)
            out.to_csv(tab_f, index=False)
            log.info("Wrote %s", tab_f)
        if fig_f.with_suffix(".png").exists() and not args.force:
            log.info("%s.png exists - kept (use --force to overwrite)", fig_f)
            continue
        rng = np.random.default_rng(args.seed)
        missed = sample(df[df["n_found"] == 0], args.n, rng)
        found = sample(df[df["n_found"] == df["models"]], args.n, rng)
        title = (
            f"Test set {s}: potholes missed by all {df['models'].iloc[0]} models vs found by all "
            f"(seed {args.seed}, random crops stratified by size)"
        )
        fig = fig_examples(missed, found, images, title, args.cols)
        for ext in ("pdf", "png"):
            fig.savefig(fig_f.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        log.info("Wrote %s.{pdf,png}", fig_f)
    if summary and not args.dry_run:
        f = tables / f"tab_miss_causes_s{args.seed}{sfx}.csv"
        new = pd.concat(summary)
        if f.exists():  # keep the rows of test sets not re-run this time
            old = pd.read_csv(f)
            new = pd.concat([old[~old["testset"].isin(new["testset"])], new])
        new.to_csv(f, index=False)
        log.info("Wrote %s", f)


if __name__ == "__main__":
    main()
