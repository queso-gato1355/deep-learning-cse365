"""Lower confidence thresholds: how many fewer potholes are missed, and at what cost?

``evaluate.py`` fixes each run's threshold where F1 is highest on the val set. Here it is also fixed
where F2 is highest (recall counts more than precision), again on the val set only. Both thresholds
are then compared on the test sets. mAP does not depend on the threshold, so it does not change.

Uses the predictions cached by ``evaluate.py`` (``outputs/eval/preds``), so no GPU is needed.
Writes ``outputs/tables/tab_threshold_s{seed}.csv`` and ``outputs/figures/fig_threshold_s{seed}.*``
(test set A); ``results.csv`` is not touched.

Usage:
    python -m src.eval.threshold              # seed 42, all test sets
    python -m src.eval.threshold --seed 43 --sets A
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval.aggregate import place_labels
from src.eval.evaluate import match
from src.utils.common import base_parser, load_config, project_path, setup_logging

log = logging.getLogger("threshold")
BETAS = {"F1": 1, "F2": 2}


def best_thresholds(val: dict[str, np.ndarray]) -> dict[str, float]:
    """Find the F1- and F2-maximising thresholds (same curves as ``evaluate.score``).

    Args:
        val: Cached val-set arrays of one run.

    Returns:
        Confidence threshold per criterion.
    """
    from ultralytics.utils.metrics import ap_per_class

    conf, n_gt = val["pred_conf"], len(val["gt_box"])
    out = ap_per_class(match(val), conf, np.zeros(len(conf)), np.zeros(n_gt))
    p, r, x = out[7][0], out[8][0], out[10]
    return {
        name: float(x[((1 + b**2) * p * r / (b**2 * p + r + 1e-16)).argmax()])
        for name, b in BETAS.items()
    }


def fig_threshold(table: pd.DataFrame, out: Path | None = None) -> plt.Figure:
    """Miss rate vs false alarms on A: one line per model, from its F1 to its F2 threshold.

    Args:
        table: Rows written by :func:`main`.
        out: Save path stem (``.pdf`` and ``.png``), or ``None``.

    Returns:
        Figure.
    """
    a = table[table["testset"] == "A"]
    d = a.pivot(index="config", columns="criterion", values=["false_alarms", "missed_pct"])
    x, y = d["false_alarms"], d["missed_pct"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(x[["F1", "F2"]].T, y[["F1", "F2"]].T, color="0.75", lw=1, zorder=1)
    ax.scatter(x["F1"], y["F1"], s=40, fc="w", ec="tab:blue", zorder=3, label="F1 threshold (now)")
    ax.scatter(x["F2"], y["F2"], s=40, color="tab:blue", zorder=3, label="F2 threshold")
    for c in d.index:
        xy = (x.loc[c, "F2"], y.loc[c, "F2"])
        ax.annotate(c, xy, fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.margins(x=0.12)
    ax.set_xlabel("False alarms on A")
    ax.set_ylabel("Miss rate (%) on A")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    place_labels(ax)
    if out:
        for ext in ("pdf", "png"):
            fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    return fig


def main() -> None:
    """CLI entry point."""
    parser = base_parser(__doc__ or "")
    parser.add_argument("--seed", type=int, default=42, help="Use the runs of this seed")
    parser.add_argument("--sets", nargs="+", help="Only these test sets (default: all)")
    args = parser.parse_args()
    setup_logging("threshold")
    ecfg = load_config("eval")
    sfx = "_quick" if args.quick else ""
    res_f = project_path(ecfg["paths"]["results"])
    res = pd.read_csv(res_f.with_name(res_f.stem + sfx + ".csv"))
    res = res[(res["seed"] == args.seed) & (res["precision"] == "fp32")]
    preds = project_path(ecfg["paths"]["preds"] + sfx)
    rows = []
    for run_id, g in res.groupby("run_id"):
        val_f = preds / run_id / "val.npz"
        if not val_f.exists():
            log.warning("[%s] no cached val predictions - skipped", run_id)
            continue
        thr = best_thresholds(dict(np.load(val_f)))
        if abs(thr["F1"] - g["conf_thr"].iloc[0]) > 1e-6:
            raise ValueError(f"{val_f}: F1 threshold differs from results.csv; re-run evaluate")
        for s in args.sets or list(ecfg["testsets"]):
            f = preds / run_id / f"{s}.npz"
            if not f.exists():
                log.warning("[%s] %s: no cached predictions - skipped", run_id, s)
                continue
            p = dict(np.load(f))
            correct, n_gt = match(p)[:, 0], len(p["gt_box"])
            for name, t in thr.items():
                keep = p["pred_conf"] >= t
                tp, n = int(correct[keep].sum()), int(keep.sum())
                rows.append(
                    {
                        "testset": s,
                        "config": g["config"].iloc[0],
                        "criterion": name,
                        "conf_thr": round(t, 3),
                        "potholes": n_gt,
                        "missed": n_gt - tp,
                        "missed_pct": round(100 * (n_gt - tp) / n_gt, 1),
                        "false_alarms": n - tp,
                        "precision_pct": round(100 * tp / n, 1) if n else np.nan,
                    }
                )
    if not rows:
        log.error("Nothing to compare: run `python -m src.eval.evaluate` first")
        return
    out = pd.DataFrame(rows).sort_values(["testset", "config", "criterion"])
    log.info("Seed %d:\n%s", args.seed, out.to_string(index=False))
    if args.dry_run:
        return
    f = project_path(ecfg["paths"]["tables"]) / f"tab_threshold_s{args.seed}{sfx}.csv"
    out.to_csv(f, index=False)
    log.info("Wrote %s", f)
    if (out["testset"] == "A").any():
        figs = project_path(ecfg["paths"]["figures"])
        fig_threshold(out, figs / f"fig_threshold_s{args.seed}{sfx}")


if __name__ == "__main__":
    main()
