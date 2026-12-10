"""Result figures (ported from the project's ``src/eval/aggregate.py``):
accuracy vs cost Pareto fronts and the rain/domain robustness curves.

The qualitative detection grid is produced by ``demo.py`` with live inference.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import tables  # noqa: E402


def _place_labels(ax: plt.Axes) -> None:
    """Move each point label to the nearby spot that overlaps other labels the least."""
    ax.figure.canvas.draw()
    placed = []
    spots = [("left", (3, 3)), ("left", (6, -3)), ("left", (3, -10)), ("right", (-6, -3))]

    def cost(t, ha, xy):
        t.set_ha(ha)
        t.set_position(xy)
        b = t.get_window_extent()
        inter = [b.intersection(b, p) for p in placed]
        outside = b.x0 < ax.bbox.x0 or b.x1 > ax.bbox.x1 or b.y0 < ax.bbox.y0
        return sum(i.width * i.height for i in inter if i) + 1e6 * outside

    for t in sorted(ax.texts, key=lambda t: -t.xy[1]):
        ha, xy = min(spots, key=lambda s: cost(t, *s))
        cost(t, ha, xy)
        placed.append(t.get_window_extent())


def fig_pareto(eff: pd.DataFrame, out: Path, metric: str = "mAP50") -> None:
    """Accuracy (``metric`` on A) vs effective GFLOPs and CPU latency, with Pareto fronts."""
    y = f"{metric} (A)"
    xs = [c for c in ["GFLOPs_eff", "CPU FP32 ms"] if c in eff] or ["params_M"]
    fig, axes = plt.subplots(1, len(xs), figsize=(5.4 * len(xs), 4.2), squeeze=False)
    for ax, x in zip(axes[0], xs):
        d = eff.dropna(subset=[x, y]).sort_values(x)
        ax.scatter(d[x], d[y], s=42, zorder=3, color="#1f77b4")
        for c, r in d.iterrows():
            ax.annotate(c, (r[x], r[y]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        front, best = [], -np.inf
        for _, r in d.iterrows():
            if r[y] > best:
                front.append((r[x], r[y]))
                best = r[y]
        if front:
            ax.step(*zip(*front), where="post", color="tab:red", lw=1.2, alpha=0.7, label="Pareto front")
        ax.set_xlabel(x.replace("GFLOPs_eff", "GFLOPs (actual input)").replace("CPU FP32 ms", "CPU latency (ms/img)"))
        ax.set_ylabel(f"{metric} on test set A")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Accuracy vs cost — lower-left is cheaper, higher is better ({metric} on A)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ax in axes[0]:
        _place_labels(ax)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_robustness(rob: pd.DataFrame, out: Path) -> None:
    """mAP50 across rain levels (A -> B1 -> B2 -> B3) with C and D as separate markers."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    levels = [c for c in ["A", "B1", "B2", "B3"] if c in rob]
    for i, (c, r) in enumerate(rob.iterrows()):
        color = plt.cm.tab20(i % 20)
        ax.plot(range(len(levels)), r[levels], marker="o", color=color, label=c, lw=1.3)
        for j, s in enumerate([s for s in ["C", "D"] if s in rob]):
            ax.scatter(len(levels) + 0.5 + j, r[s], color=color, marker="s^"[j], s=34)
    ticks = ["clear (A)", "drizzle (B1)", "heavy (B2)", "torrential (B3)"][: len(levels)]
    extra = [s for s in ["MWPD normal (C)", "MWPD rain (D)"] if s[-2] in rob]
    ax.set_xticks(list(range(len(levels))) + [len(levels) + 0.5 + j for j in range(len(extra))])
    ax.set_xticklabels(ticks + extra, rotation=20, fontsize=8)
    ax.set_ylabel("mAP50")
    ax.set_title("Robustness: accuracy collapses off clear, in-domain data", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_all(res: pd.DataFrame, spd: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Build the Pareto and robustness figures; return the PNG paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eff = tables.efficiency_table(res, spd)
    eff50 = eff.assign(**{"mAP50 (A)": tables.seed_stats(res, "mAP50", "A")["mean"]})
    rob = tables.robustness_table(res)
    fig_pareto(eff50, out_dir / "fig_accuracy_vs_cost", metric="mAP50")
    fig_robustness(rob, out_dir / "fig_robustness")
    return [out_dir / "fig_accuracy_vs_cost.png", out_dir / "fig_robustness.png"]
