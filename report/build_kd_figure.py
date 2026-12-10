"""Knowledge-distillation figure for the slides: student, distilled student and teacher on A, C, D.

mAP50 per test set, mean of seeds 42/43 with the seed std as error bars. Shows that the teacher
(yolo26s) is barely better than the student on A and worse off-domain, and that the distilled
student moves toward the teacher on C.

Run from the repo root: ``python report/build_kd_figure.py``.
Writes ``outputs/figures/fig_kd_teacher_student.{png,pdf}``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results" / "results.csv"
OUT = ROOT / "outputs" / "figures" / "fig_kd_teacher_student"

MODELS = [
    ("yolo26n_rdd_640", "Student: yolo26n", "#2a7ae2"),
    ("yolo26n_rdd_640_kd-yolo26s", "Student + KD", "#f28c28"),
    ("yolo26s_rdd_640", "Teacher: yolo26s (4×)", "#8a94a0"),
]
TESTSETS = [("A", "A · clear, same domain"), ("C", "C · other dataset"), ("D", "D · real rain")]


def load() -> dict[tuple[str, str], list[float]]:
    """Read per-seed FP32 mAP50 for the three configs.

    Returns:
        Map of (config, test set) to the list of per-seed mAP50 values.
    """
    out: dict[tuple[str, str], list[float]] = {}
    with RESULTS.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["precision"] == "fp32" and not r["tag"]:
                out.setdefault((r["config"], r["testset"]), []).append(float(r["mAP50"]))
    return out


def main() -> None:
    """Draw the grouped bar chart and save it as PNG and PDF."""
    data = load()
    fig, ax = plt.subplots(figsize=(10, 3.9))
    x = np.arange(len(TESTSETS))
    w = 0.26
    for i, (cfg, label, color) in enumerate(MODELS):
        vals = [data[(cfg, t)] for t, _ in TESTSETS]
        m = [mean(v) for v in vals]
        s = [stdev(v) if len(v) > 1 else 0.0 for v in vals]
        pos = x + (i - 1) * w
        ax.bar(pos, m, w - 0.03, color=color, label=label, zorder=2)
        ax.errorbar(pos, m, yerr=s, fmt="none", ecolor="#333", elinewidth=1, capsize=3, zorder=3)
        for p, v, e in zip(pos, m, s, strict=True):
            ax.text(p, v + e + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5)

    # Off-domain: the distilled student drops toward the teacher.
    c = 1
    ax.annotate(
        "",
        xy=(x[c] + 0.02, 0.268),
        xytext=(x[c] - w + 0.02, 0.305),
        arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 1.6},
    )
    ax.text(x[c], 0.36, "KD pulls the student\ntoward the teacher", ha="center", fontsize=10,
            color="#c0392b")
    ax.text(x[0], 0.66, "teacher barely better (n.s.)", ha="center", fontsize=10, color="#555")

    ax.set_xticks(x, [t for _, t in TESTSETS], fontsize=11)
    ax.set_ylabel("mAP50", fontsize=11)
    ax.set_ylim(0, 0.72)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=220, bbox_inches="tight")
    print("wrote", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
