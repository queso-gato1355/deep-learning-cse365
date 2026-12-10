"""Slide summary figures on mAP50: model family vs cost, and ensembles vs single models.

- ``fig_family_frontier``: mAP50 on A against CPU latency for the five base models.
- ``fig_ensemble_focus``: mAP50 on A, C and D for the baseline, yolo26s and the best ensembles.

Run from the repo root: ``python report/build_summary_figures.py`` (needs pandas and matplotlib).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_stub = types.ModuleType("src.eval.evaluate")
for _n in ("results_file", "box_iou", "score", "size_ap"):
    setattr(_stub, _n, None)
sys.modules.setdefault("src.eval.evaluate", _stub)

from src.eval import aggregate as agg  # noqa: E402

FIG = ROOT / "outputs" / "figures"
FAMILY = {
    "yolov8n_rdd_640": "YOLOv8-n",
    "yolov8s_rdd_640": "YOLOv8-s",
    "yolo26n_rdd_640": "YOLO26-n (base)",
    "yolo26s_rdd_640": "YOLO26-s",
    "rtdetr-l_rdd_640": "RT-DETR-L",
}
ENS = {
    "yolo26n_rdd_640": ("YOLO26-n (base)", "#2a7ae2"),
    "yolo26s_rdd_640": ("YOLO26-s (4× params)", "0.6"),
    "yolo26n_480+320 (avg)": ("ens. n@480 + n@320", "#9ecae1"),
    "yolo26n_640+480 (avg)": ("ens. n@640 + n@480", "#f28e2b"),
    "yolov8n+yolo26n (avg)": ("ens. v8n + 26n", "#c0392b"),
}


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure as PNG and PDF in ``outputs/figures``.

    Args:
        fig: Figure.
        name: File stem.
    """
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def family_frontier(res: pd.DataFrame, eff: pd.DataFrame) -> None:
    """mAP50 on A vs CPU latency for the base model family.

    Args:
        res: Per-run results.
        eff: Efficiency table.
    """
    st = agg.seed_stats(res, "mAP50", "A").loc[list(FAMILY)]
    ms = eff.loc[list(FAMILY), "CPU FP32 ms"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    base = "yolo26n_rdd_640"
    ax.axhspan(
        st.loc[base, "mean"] - st.loc[base, "std"],
        st.loc[base, "mean"] + st.loc[base, "std"],
        color="#2a7ae2",
        alpha=0.12,
        lw=0,
        label="base ± seed std",
    )
    for c, name in FAMILY.items():
        is_base = c == base
        ax.errorbar(
            ms[c],
            st.loc[c, "mean"],
            yerr=st.loc[c, "std"],
            fmt="o",
            ms=12 if is_base else 8,
            color="#2a7ae2" if is_base else "0.45",
            mec="k",
            mew=0.6,
            capsize=3,
            zorder=3,
        )
        ax.annotate(
            f"{name}\n{st.loc[c, 'mean']:.3f} · {ms[c]:.1f} ms",
            (ms[c], st.loc[c, "mean"]),
            xytext=(-12 if c == "rtdetr-l_rdd_640" else 12, 0),
            textcoords="offset points",
            ha="right" if c == "rtdetr-l_rdd_640" else "left",
            va="center",
            fontsize=9,
            fontweight="bold" if is_base else "normal",
        )
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100], ["10", "20", "50", "100"])
    ax.set_xlabel("CPU latency, FP32, batch 1 (ms, log scale)")
    ax.set_ylabel("mAP50 on A (seed mean ± std)")
    ax.set_ylim(0.505, 0.6)
    ax.set_xlim(7, 190)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_family_frontier")


def ensemble_focus() -> None:
    """mAP50 on test set A: baseline, yolo26s and three ensembles, with CPU time per frame."""
    t = pd.read_csv(ROOT / "outputs" / "tables" / "tab_ensemble.csv", index_col=0).loc[list(ENS)]
    cell = t["mAP50 (A)"].astype(str).str.split(" ± ")
    mean = cell.str[0].astype(float)
    std = cell.str[1].astype(float).fillna(0.0)
    ms = t["CPU FP32 ms"].astype(float)
    x = np.arange(len(ENS))
    fig, ax = plt.subplots(figsize=(10, 4.4))
    base = "yolo26n_rdd_640"
    ax.axhspan(
        mean[base] - std[base],
        mean[base] + std[base],
        color="#2a7ae2",
        alpha=0.12,
        lw=0,
        label="base ± seed std",
    )
    ax.bar(
        x, mean, 0.62, yerr=std, capsize=4, color=[c for _, c in ENS.values()], edgecolor="white"
    )
    for i, c in enumerate(ENS):
        ax.text(
            i,
            mean[c] + std[c] + 0.006,
            f"{mean[c]:.3f}",
            ha="center",
            fontsize=12,
            fontweight="bold",
        )
    ax.set_xticks(x, [f"{n}\n{ms[c]:.1f} ms CPU" for c, (n, _) in ENS.items()], fontsize=9.5)
    ax.set_ylabel("mAP50 on A (seed mean ± std)")
    ax.set_ylim(0.45, 0.63)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_ensemble_focus")


def main() -> None:
    """Build both figures."""
    res, spd = agg.load(False)
    family_frontier(res, agg.efficiency_table(res, spd))
    ensemble_focus()


if __name__ == "__main__":
    main()
