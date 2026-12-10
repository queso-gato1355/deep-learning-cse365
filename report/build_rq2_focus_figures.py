"""Focused RQ2 figures for the slides, all on the headline metric mAP50 where it exists.

- ``fig_resolution_focus``: yolo26n at 320/480/640/960 only: mAP50 with cost, and AP by size.
- ``fig_p2_example``: the P2 head fires on a distant pothole the P3 head already finds.
- ``fig_aug_mAP50``: base vs strong augmentation (E6), mAP50 per test set.
- ``fig_fp16``: re-rendered on mAP50 through :func:`src.eval.aggregate.fig_fp16`.

Run from the repo root: ``python report/build_rq2_focus_figures.py``. Needs pandas and
matplotlib; ``src.eval.evaluate`` (torch) is stubbed, as nothing here evaluates a model.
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
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_stub = types.ModuleType("src.eval.evaluate")
for _n in ("results_file", "box_iou", "score", "size_ap"):
    setattr(_stub, _n, None)
sys.modules.setdefault("src.eval.evaluate", _stub)

from src.eval import aggregate as agg  # noqa: E402

FIG = ROOT / "outputs" / "figures"
BASE, VAR, HI = "#2a7ae2", "#f28e2b", "#1a7f37"
RES = {
    "yolo26n_rdd_320": "320",
    "yolo26n_rdd_480": "480",
    "yolo26n_rdd_640": "640 (base)",
    "yolo26n_rdd_960": "960",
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


def resolution_focus(res: pd.DataFrame, eff: pd.DataFrame) -> None:
    """mAP50 and cost per input resolution, and AP per pothole size.

    Args:
        res: Per-run results.
        eff: Efficiency table.
    """
    cf = list(RES)
    m50 = agg.seed_stats(res, "mAP50", "A").loc[cf]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    x = np.arange(len(cf))
    colors = ["#c0392b", HI, BASE, "0.6"]
    ax.bar(x, m50["mean"], 0.6, yerr=m50["std"], capsize=3, color=colors)
    for i, c in enumerate(cf):
        ax.text(
            i,
            m50.loc[c, "mean"] + 0.025,
            f"{m50.loc[c, 'mean']:.3f}",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_xticks(
        x,
        [
            f"{RES[c]}\n{eff.loc[c, 'GFLOPs_eff']:.1f} GFLOPs\n{eff.loc[c, 'CPU FP32 ms']:.1f} ms"
            for c in cf
        ],
        fontsize=8.5,
    )
    ax.set_xlabel("input resolution (px) · cost")
    ax.set_ylabel("mAP50 on A (seed mean ± std)")
    ax.set_ylim(0, 0.7)
    ax.set_title("480: n.s. drop at −44% GFLOPs · 320: clearly worse", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    sizes = {"AP_small": "small (<32²)", "AP_medium": "medium", "AP_large": "large (≥96²)"}
    w = 0.26
    for k, (col, name) in enumerate(sizes.items()):
        s = agg.seed_stats(res, col, "A").loc[cf]
        ax.bar(
            x + (k - 1) * w,
            s["mean"],
            w,
            yerr=s["std"],
            capsize=2,
            label=name,
            color=["#9ecae1", "#4292c6", "#08519c"][k],
        )
    small = agg.seed_stats(res, "AP_small", "A").loc[cf, "mean"]
    drop = small.iloc[0] / small.iloc[2] - 1
    ax.annotate(
        f"small: {small.iloc[2]:.3f} → {small.iloc[0]:.3f} ({100 * drop:+.0f}%)",
        xy=(0 - w, small.iloc[0]),
        xytext=(-0.45, 0.285),
        fontsize=9.5,
        color="#c0392b",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#c0392b"},
    )
    ax.set_xticks(x, [RES[c] for c in cf])
    ax.set_xlabel("input resolution (px)")
    ax.set_ylabel("AP50-95 on A by pothole size")
    ax.set_ylim(0, 0.31)
    ax.set_title("Small potholes go first (size AP is only logged as AP50-95)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right", ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig_resolution_focus")


def p2_example() -> None:
    """Zoomed panels from the layer figures: base final prediction, P2 head score map, P2 final."""
    layers = FIG / "layers"
    img = "China_MotorBike_000127"
    zoom = (0, 20, 309, 150)  # upper part of each 309-px panel, where the distant pothole is
    panels = [
        (
            f"fig_layers_yolo26n_rdd_640_{img}.png",
            (1064, 808, 1373, 1117),
            "Base (P3–P5 heads): found by P3",
            HI,
        ),
        (
            f"fig_layers_yolo26n-p2_rdd_640_{img}.png",
            (59, 808, 367, 1117),
            "Extra P2 head (stride 4): fires on it too",
            "#555",
        ),
        (
            f"fig_layers_yolo26n-p2_rdd_640_{img}.png",
            (1400, 808, 1708, 1117),
            "P2 model final: same single hit",
            "#555",
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.6))
    for ax, (f, box, title, color) in zip(axes, panels, strict=True):
        p = Image.open(layers / f).convert("RGB").crop(box).crop(zoom)
        ax.imshow(p)
        ax.set_title(title, fontsize=11, color=color)
        ax.axis("off")
    fig.text(
        0.5,
        -0.02,
        "Same RDD frame (China_MotorBike_000127), zoomed on the distant pothole. "
        "The P2 head adds +44% GFLOPs but only re-finds what P3 already finds.",
        ha="center",
        fontsize=9,
        color="#555",
    )
    fig.tight_layout()
    save(fig, "fig_p2_example")


def aug_map50(res: pd.DataFrame) -> None:
    """Base vs strong augmentation (E6), mAP50 per test set.

    Args:
        res: Per-run results.
    """
    aug = pd.read_csv(ROOT / "outputs" / "results" / "results_aug.csv")
    aug = aug[aug["precision"] == "fp32"]
    base = res[(res["config"] == "yolo26n_rdd_640") & (res["precision"] == "fp32")]
    sets = ["A", "B1", "B2", "B3", "C", "D"]
    names = {
        "A": "A\nclear",
        "B1": "B1\ndrizzle",
        "B2": "B2\nheavy",
        "B3": "B3\ntorrential",
        "C": "C\nother data",
        "D": "D\nreal rain",
    }
    g = [d.groupby("testset")["mAP50"].agg(["mean", "std"]).reindex(sets) for d in (base, aug)]
    x, w = np.arange(len(sets)), 0.38
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(
        x - w / 2, g[0]["mean"], w, yerr=g[0]["std"], capsize=2, color=BASE, label="yolo26n (base)"
    )
    ax.bar(
        x + w / 2,
        g[1]["mean"],
        w,
        yerr=g[1]["std"],
        capsize=2,
        color=VAR,
        label="+ strong augmentation (E6)",
    )
    for i, s in enumerate(sets):
        d = g[1].loc[s, "mean"] - g[0].loc[s, "mean"]
        top = max(
            g[0].loc[s, "mean"] + g[0].loc[s, "std"], g[1].loc[s, "mean"] + g[1].loc[s, "std"]
        )
        color = HI if d > 0.01 else "#c0392b" if d < -0.01 else "0.4"
        ax.text(
            i,
            top + 0.02,
            f"{d:+.3f}" if abs(d) >= 0.0005 else "0.000",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=color,
        )
    ax.set_xticks(x, [names[s] for s in sets])
    ax.set_ylabel("mAP50 (seed mean ± std)")
    ax.set_ylim(0, 0.68)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig_aug_mAP50")


def main() -> None:
    """Build all focused RQ2 figures."""
    res, spd = agg.load(False)
    eff = agg.efficiency_table(res, spd)
    resolution_focus(res, eff)
    p2_example()
    aug_map50(res)
    agg.fig_fp16(res, eff, FIG / "fig_fp16")
    plt.close("all")


if __name__ == "__main__":
    main()
