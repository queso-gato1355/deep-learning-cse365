"""Draw the report's model-architecture schematics and the lower-bound Pareto figure.

Figures are language-neutral (English labels) so the English and Korean reports share them.
The diagrams carry NO in-figure title and only short labels: the title and the details go in the
LaTeX caption, so the diagram itself fills the figure width and the box text stays large on the
page. One data unit equals one inch, so font sizes read directly. Vector PDF + PNG are written to
``outputs/figures/arch/`` (and ``outputs/figures/`` for the results figure). Run from the project
root:

    deep_learning/Scripts/python report/build_report_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
ARCH = ROOT / "outputs/figures/arch"
FIG = ROOT / "outputs/figures"
ARCH.mkdir(parents=True, exist_ok=True)

C = {
    "in": "#E3EBF4", "back": "#CBDCF1", "neck": "#F3E0C4", "head": "#D2E9D2",
    "tf": "#E6D4EC", "add": "#F4C9C9", "teach": "#D5E2F0", "stu": "#D2E9D2",
    "loss": "#FBE4BE", "muted": "#E6E6E6",
}
EDGE = "#2f3b47"
GREY = "#566675"
FS = 13.5  # default in-box font (points); 1 data unit = 1 inch


def box(ax, x, y, w, h, text, fc, fs=FS, bold=True, ec=EDGE, lw=1.4, tc_="#141a21"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.07",
                                mutation_scale=1, linewidth=lw, edgecolor=ec, facecolor=fc, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc_, zorder=5)
    return (x, y, w, h)


def arrow(ax, p1, p2, color=EDGE, lw=1.8, rad=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=16, lw=lw,
                                 color=color, connectionstyle=f"arc3,rad={rad}", zorder=2))


def rc(b): return (b[0] + b[2], b[1] + b[3] / 2)
def lc(b): return (b[0], b[1] + b[3] / 2)
def tc(b): return (b[0] + b[2] / 2, b[1] + b[3])
def bc(b): return (b[0] + b[2] / 2, b[1])


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.margins(0)
    return fig, ax


def save(fig, name, d=ARCH):
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04, dpi=200)
    plt.close(fig)
    print("wrote", d / f"{name}.pdf")


# --------------------------------------------------------------------------- 1. YOLO
def fig_yolo():
    fig, ax = canvas(8.2, 2.5)
    y, h = 0.5, 1.5
    a = box(ax, 0.1, y, 1.45, h, "Input\n640$^2$", C["in"])
    b = box(ax, 1.85, y, 2.35, h, "Backbone\nCSP / C3k2\nstrides 8/16/32", C["back"], fs=12.5)
    c = box(ax, 4.5, y, 1.75, h, "PAN neck\nFPN + PAN", C["neck"])
    d = box(ax, 6.55, y, 1.55, h, "3 heads\nP3 P4 P5\n80/40/20", C["head"], fs=12.5)
    for p, q in zip((a, b, c), (b, c, d)):
        arrow(ax, rc(p), lc(q))
    save(fig, "fig_arch_yolo")


# --------------------------------------------------------------------------- 2. P2
def fig_p2():
    fig, ax = canvas(8.4, 3.6)
    y, h = 2.0, 1.4
    a = box(ax, 0.1, y, 1.4, h, "Input\n640$^2$", C["in"])
    b = box(ax, 1.8, y, 2.1, h, "Backbone\nCSP / C3k2", C["back"])
    c = box(ax, 4.2, y, 2.0, h, "PAN neck\n(+ P2 path)", C["neck"])
    d = box(ax, 6.5, y, 1.75, h, "4 heads\nP2 P3 P4 P5", C["head"], fs=12.5)
    for p, q in zip((a, b, c), (b, c, d)):
        arrow(ax, rc(p), lc(q))
    add = box(ax, 1.8, 0.35, 4.4, 1.15,
              "Added: stride-4 P2 tap + head\nrandom init, +44% GFLOPs (5.9$\\rightarrow$8.5)",
              C["add"], fs=12.5, tc_="#6e2626")
    arrow(ax, tc(add), (add[0] + add[2] / 2, c[1]), color="#9a4b4b", rad=0.0)
    arrow(ax, (add[0] + 1.0, add[1] + add[3]), (b[0] + b[2] / 2, b[1]), color="#9a4b4b", rad=0.15)
    save(fig, "fig_arch_p2")


# --------------------------------------------------------------------------- 3. RT-DETR
def fig_rtdetr():
    fig, ax = canvas(8.4, 2.3)
    y, h = 0.5, 1.4
    a = box(ax, 0.1, y, 1.4, h, "Input\n640$^2$", C["in"])
    b = box(ax, 1.8, y, 2.15, h, "CNN backbone\n(ResNet)", C["back"])
    c = box(ax, 4.25, y, 2.3, h, "Transformer\nencoder + decoder\n(object queries)", C["tf"], fs=12)
    d = box(ax, 6.85, y, 1.45, h, "Predict\n(no NMS)", C["head"])
    for p, q in zip((a, b, c), (b, c, d)):
        arrow(ax, rc(p), lc(q))
    save(fig, "fig_arch_rtdetr")


# --------------------------------------------------------------------------- 4. Distillation
def fig_distill():
    fig, ax = canvas(8.6, 4.0)
    tb = box(ax, 0.1, 2.85, 2.2, 1.05, "Teacher: yolo26s\n(frozen)", C["teach"], fs=12.5)
    tn = box(ax, 2.6, 2.85, 1.95, 1.05, "neck feats\nP3/P4/P5", C["neck"], fs=12.5)
    sb = box(ax, 0.1, 0.35, 2.2, 1.05, "Student: yolo26n\n(trained)", C["stu"], fs=12.5)
    sn = box(ax, 2.6, 0.35, 1.95, 1.05, "neck feats\nP3/P4/P5", C["neck"], fs=12.5)
    pr = box(ax, 4.85, 0.35, 1.7, 1.05, "1$\\times$1\nprojector", C["muted"], fs=12.5)
    ms = box(ax, 6.75, 1.6, 1.75, 1.05, "feature MSE\n(conf-weighted)", C["loss"], fs=11.5)
    lo = box(ax, 2.9, 1.65, 3.2, 0.95, "Loss = detection + 6$\\times$distill", C["loss"], fs=12.5)
    arrow(ax, rc(tb), lc(tn))
    arrow(ax, rc(sb), lc(sn))
    arrow(ax, rc(sn), lc(pr))
    arrow(ax, rc(tn), (ms[0] + 0.3, ms[1] + ms[3]), color=GREY, rad=-0.2)
    arrow(ax, rc(pr), (ms[0] + 0.3, ms[1]), color=GREY, rad=0.2)
    arrow(ax, lc(ms), rc(lo), color=GREY)
    arrow(ax, bc(lo), tc(sb), color=GREY)
    save(fig, "fig_arch_distill")


# --------------------------------------------------------------------------- 5. Baselines
def fig_baseline():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.5))
    for ax in (ax1, ax2):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off"); ax.margins(0)
    # (A) vertical flow so the big text fits in a narrow panel.
    a1 = box(ax1, 1.1, 7.8, 7.8, 1.5, "Train GT boxes (cx,cy,w,h)", C["in"], fs=12.5)
    a2 = box(ax1, 1.1, 5.3, 7.8, 1.5, "k-means $\\rightarrow$ 20 boxes", C["muted"], fs=12.5)
    a3 = box(ax1, 1.1, 2.8, 7.8, 1.5, "same 20 boxes on every image", C["head"], fs=12.5)
    arrow(ax1, bc(a1), tc(a2)); arrow(ax1, bc(a2), tc(a3))
    ax1.text(5.0, 1.4, "no network $\\cdot$ 0 GFLOPs $\\cdot$ mAP50 $\\approx$ 0",
             ha="center", fontsize=12.5, color="#6e2626", fontweight="bold")
    ax1.set_title("(A) Non-learned prior detector", fontsize=13)
    # (B) branch: one network, two inits.
    net = box(ax2, 2.5, 7.8, 5.0, 1.5, "yolo26n (same recipe)", C["stu"], fs=12.5)
    co = box(ax2, 0.3, 4.0, 4.4, 1.7, "COCO-pretrained\n606/708 tensors", C["back"], fs=12.5)
    rd = box(ax2, 5.3, 4.0, 4.4, 1.7, "random init\n0/708 = E7", C["add"], fs=12.5, tc_="#6e2626")
    arrow(ax2, (net[0] + net[2] * 0.33, net[1]), tc(co), color=GREY, rad=0.15)
    arrow(ax2, (net[0] + net[2] * 0.67, net[1]), tc(rd), color=GREY, rad=-0.15)
    ax2.text(5.0, 2.4, "gap = transfer-learning gain",
             ha="center", fontsize=12.5, color="#141a21", fontweight="bold")
    ax2.set_title("(B) From-scratch lower bound", fontsize=13)
    for ext in ("pdf", "png"):
        fig.savefig(ARCH / f"fig_arch_baseline.{ext}", bbox_inches="tight", pad_inches=0.05, dpi=200)
    plt.close(fig)
    print("wrote", ARCH / "fig_arch_baseline.pdf")


# --------------------------------------------------------------------------- 6. Lower-bound Pareto
def fig_lowerbound():
    def load(p):
        if not Path(p).exists():
            return pd.DataFrame()
        d = pd.read_csv(p)
        d["config"] = d["run_id"].str.replace(r"_s\d+$", "", regex=True)
        return d

    allr = pd.concat([load(ROOT / "outputs/results/results.csv"),
                      load(ROOT / "outputs/results/results_baseline.csv")], ignore_index=True)
    a = allr[(allr.testset == "A") & (allr.precision == "fp32")]
    # (config, label, colour, marker, annotation offset, fixed x | None).
    # The untrained model has no logged GFLOPs (it was never trained); it is the yolo26n
    # architecture, so it is pinned at 5.9 GFLOPs -- the same x as from-scratch and pretrained,
    # which makes the untrained -> from-scratch -> pretrained ladder read vertically.
    spec = [
        ("untrained_yolo26n_coco", "untrained yolo26n (COCO)", "#7f7f7f", "X", (10, 7), 5.9),
        ("prior_kmeans20", "prior (non-learned)", "#b23b3b", "D", (10, -16), None),
        ("yolo26n-scratch_rdd_640", "from-scratch", "#e08214", "s", (12, -4), None),
        ("yolo26n_rdd_640", "yolo26n (pretrained)", "#2166ac", "o", (-4, 12), None),
        ("yolo26s_rdd_640", "yolo26s", "#4393c3", "o", (6, -16), None),
        ("rtdetr-l_rdd_640", "RT-DETR-L", "#5aae61", "^", (-30, 12), None),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for cfg, label, col, mk, off, fx in spec:
        sub = a[a.config == cfg]
        if sub.empty:
            continue
        x = fx if fx is not None else sub["gflops_train_input"].mean()
        y = sub["mAP50"].mean()
        ax.scatter(x, y, s=110, color=col, marker=mk, edgecolor="#222", linewidth=0.7, zorder=3)
        ax.annotate(f"{label}  {y:.3f}", (x, y), xytext=off, textcoords="offset points",
                    fontsize=9.5, color="#222")
    ax.set_xscale("symlog", linthresh=5)
    ax.set_xlabel("GFLOPs (training input; symlog, smaller = lighter)", fontsize=10.5)
    ax.set_ylabel("Test-set A  mAP50", fontsize=10.5)
    ax.grid(alpha=0.3)
    ax.set_ylim(-0.04, 0.64)
    ax.set_xlim(-0.5, 220)
    plt.tight_layout()
    save(fig, "fig_lowerbound", d=FIG)


if __name__ == "__main__":
    fig_yolo()
    fig_p2()
    fig_rtdetr()
    fig_distill()
    fig_baseline()
    fig_lowerbound()
    print("done.")
