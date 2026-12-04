"""Potholes that every model misses: are the misses caused by hard data or by the models?

For each ground-truth pothole, count how many models find it (IoU >= 0.5, at each run's val-fixed
confidence threshold). A pothole missed by every model points to hard or ambiguous data; one found
by only some models points to differences between the models.

Uses the predictions cached by ``evaluate.py`` (``outputs/eval/preds``), so no GPU is needed.
Writes ``outputs/tables/tab_common_misses_s{seed}.csv`` and
``outputs/figures/fig_common_misses_s{seed}.*``.

Usage:
    python -m src.eval.common_misses              # seed 42, all test sets
    python -m src.eval.common_misses --seed 43 --sets A
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval.evaluate import box_iou
from src.utils.common import base_parser, load_config, project_path, setup_logging

log = logging.getLogger("common_misses")
SIZES = {"small": (0, 32**2), "medium": (32**2, 96**2), "large": (96**2, np.inf)}


def found_mask(p: dict[str, np.ndarray], conf_thr: float) -> np.ndarray:
    """Mark the ground-truth boxes a model finds (same greedy matching as ``evaluate.match``).

    Args:
        p: Cached arrays of one run and test set.
        conf_thr: The run's confidence threshold.

    Returns:
        Bool array aligned with ``p["gt_box"]``.
    """
    found = np.zeros(len(p["gt_box"]), bool)
    keep = p["pred_conf"] >= conf_thr
    for i in np.unique(p["gt_img"]):
        gi = np.flatnonzero(p["gt_img"] == i)
        pi = np.flatnonzero(keep & (p["pred_img"] == i))
        pi = pi[np.argsort(-p["pred_conf"][pi])]
        iou = box_iou(p["gt_box"][gi], p["pred_box"][pi])
        for j in range(len(pi)):
            free = np.where(found[gi], 0, iou[:, j])
            if free.max() >= 0.5:
                found[gi[free.argmax()]] = True
    return found


def summarize(n_found: np.ndarray, n_models: int, gt_box: np.ndarray) -> list[dict]:
    """Count potholes by how many models find them, for all sizes and per COCO size.

    Args:
        n_found: Number of models that find each pothole.
        n_models: Number of models compared.
        gt_box: Ground-truth boxes (``xyxy`` pixels of the original image).

    Returns:
        One row per size group.
    """
    area = (gt_box[:, 2:] - gt_box[:, :2]).prod(1)
    groups = {"all": np.ones(len(area), bool)}
    groups |= {k: (area >= lo) & (area < hi) for k, (lo, hi) in SIZES.items()}
    rows = []
    for size, g in groups.items():
        n = n_found[g]
        if len(n) == 0:
            continue
        none, every = int((n == 0).sum()), int((n == n_models).sum())
        rows.append(
            {
                "size": size,
                "potholes": len(n),
                "missed_by_all": none,
                "missed_by_all_pct": round(100 * none / len(n), 1),
                "found_by_some": len(n) - none - every,
                "found_by_some_pct": round(100 * (len(n) - none - every) / len(n), 1),
                "found_by_all": every,
                "found_by_all_pct": round(100 * every / len(n), 1),
            }
        )
    return rows


def fig_common_misses(table: pd.DataFrame, out: Path | None = None) -> plt.Figure:
    """Share of potholes found by no, some or all models, per test set.

    Args:
        table: Rows written by :func:`main`.
        out: Save path stem (``.pdf`` and ``.png``), or ``None``.

    Returns:
        Figure.
    """
    names = {
        "missed_by_all_pct": "Missed by all models",
        "found_by_some_pct": "Found by some",
        "found_by_all_pct": "Found by all",
    }
    share = table[table["size"] == "all"].set_index("testset")[list(names)].rename(columns=names)
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(share) + 1.8))
    share.plot.barh(stacked=True, ax=ax, color=["#08519c", "#6baed6", "#d6e6f4"], edgecolor="w")
    for c, ink in zip(ax.containers, ["w", "k", "k"], strict=True):
        text = [f"{v:.0f}%" if v >= 5 else "" for v in c.datavalues]
        ax.bar_label(c, labels=text, label_type="center", color=ink, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of ground-truth potholes (%)")
    ax.set_ylabel("Test set")
    ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    if out:
        for ext in ("pdf", "png"):
            fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    return fig


def main() -> None:
    """CLI entry point."""
    parser = base_parser(__doc__ or "")
    parser.add_argument("--seed", type=int, default=42, help="Compare the runs of this seed")
    parser.add_argument("--sets", nargs="+", help="Only these test sets (default: all)")
    args = parser.parse_args()
    setup_logging("common_misses")
    ecfg = load_config("eval")
    sfx = "_quick" if args.quick else ""
    res_f = project_path(ecfg["paths"]["results"])
    res = pd.read_csv(res_f.with_name(res_f.stem + sfx + ".csv"))
    res = res[(res["seed"] == args.seed) & (res["precision"] == "fp32")]
    preds = project_path(ecfg["paths"]["preds"] + sfx)
    rows = []
    for s in args.sets or list(ecfg["testsets"]):
        masks, gt = [], None
        for _, r in res[res["testset"] == s].iterrows():
            f = preds / r["run_id"] / f"{s}.npz"
            if not f.exists():
                log.warning("[%s] %s: no cached predictions - skipped", r["run_id"], s)
                continue
            p = dict(np.load(f))
            if gt is not None and not np.array_equal(gt, p["gt_box"]):
                raise ValueError(f"{f}: ground truth differs from the other runs; re-run evaluate")
            gt = p["gt_box"]
            found = found_mask(p, r["conf_thr"])
            if abs(found.mean() - r["R"]) > 1e-6:
                raise ValueError(f"{f}: recall {found.mean():.4f} != results.csv {r['R']:.4f}")
            masks.append(found)
        if len(masks) < 2:
            log.warning("%s: fewer than two runs with predictions - skipped", s)
            continue
        for row in summarize(np.sum(masks, axis=0), len(masks), gt):
            rows.append({"testset": s, "models": len(masks)} | row)
    if not rows:
        log.error("Nothing to compare: run `python -m src.eval.evaluate` first")
        return
    out = pd.DataFrame(rows)
    log.info("Seed %d:\n%s", args.seed, out.to_string(index=False))
    if args.dry_run:
        return
    f = project_path(ecfg["paths"]["tables"]) / f"tab_common_misses_s{args.seed}{sfx}.csv"
    out.to_csv(f, index=False)
    log.info("Wrote %s", f)
    figs = project_path(ecfg["paths"]["figures"])
    fig_common_misses(out, figs / f"fig_common_misses_s{args.seed}{sfx}")


if __name__ == "__main__":
    main()
