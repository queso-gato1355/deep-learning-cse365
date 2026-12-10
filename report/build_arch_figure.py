"""Detailed YOLO26-n architecture figure for the "model" slide.

Draws the 1-class YOLO26-n we train, layer by layer, at a 640x640 input: the backbone
(Conv + C3k2 stages, SPPF, C2PSA), the FPN top-down and PAN bottom-up neck, and the three
NMS-free one-to-one heads at stride 8/16/32. Channel counts are the yolo26.yaml values scaled
by the "n" width factor (0.25); spatial sizes follow from the strides. Numbered markers (1-5)
point at the design choices that the next slide uses to justify YOLO for this problem.

Source of the layer list: Ultralytics ``cfg/models/26/yolo26.yaml`` and the YOLO26 docs.

Run from the repo root: ``python report/build_arch_figure.py``.
Writes ``outputs/figures/fig_yolo26n_arch.{png,pdf}``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "slides" / "diagram_assets"
OUT = ROOT / "outputs" / "figures" / "fig_yolo26n_arch"

INK = "#1F293D"
MUTED = "#5B6577"
COLORS = {  # fill, edge
    "backbone": ("#DCE8FA", "#3B6FB6"),
    "neck": ("#FDEBD3", "#C77C1E"),
    "head": ("#DDF1E1", "#2F8A4C"),
    "io": ("#EEF0F4", "#5B6577"),
}
ROW_Y = {"stem": 6.05, "p2": 5.05, "p3": 3.75, "p4": 2.45, "p5": 1.15}  # block centres
BOX_H = 0.78


def block(ax: Axes, x: float, y: float, w: float, title: str, sub: str, kind: str) -> None:
    """Draw one rounded block with a bold title and a smaller second line.

    Args:
        ax: Target axes.
        x: Left edge.
        y: Vertical centre.
        w: Width.
        title: First (bold) line.
        sub: Second line (shape / channels).
        kind: Colour key in ``COLORS``.
    """
    fill, edge = COLORS[kind]
    ax.add_patch(
        FancyBboxPatch(
            (x, y - BOX_H / 2), w, BOX_H, boxstyle="round,pad=0,rounding_size=0.08",
            fc=fill, ec=edge, lw=1.4,
        )
    )
    ax.text(x + w / 2, y + 0.14, title, ha="center", va="center", fontsize=9.5,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y - 0.19, sub, ha="center", va="center", fontsize=8.5, color=MUTED)


def arrow(ax: Axes, p: tuple[float, float], q: tuple[float, float], color: str = MUTED,
          rad: float = 0.0) -> None:
    """Draw an arrow from p to q.

    Args:
        ax: Target axes.
        p: Start point.
        q: End point.
        color: Arrow colour.
        rad: Curvature (0 = straight).
    """
    ax.add_patch(
        FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.3, color=color,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1)
    )


def marker(ax: Axes, x: float, y: float, n: int) -> None:
    """Draw a numbered circle that the next slide refers to.

    Args:
        ax: Target axes.
        x: Centre x.
        y: Centre y.
        n: Number shown.
    """
    ax.add_patch(Circle((x, y), 0.19, fc="#D62D20", ec="white", lw=1.5, zorder=5))
    ax.text(x, y - 0.01, str(n), ha="center", va="center", fontsize=10, fontweight="bold",
            color="white", zorder=6)


def image(ax: Axes, path: Path, x: float, y: float, w: float, h: float) -> None:
    """Place a photo inside the axes.

    Args:
        ax: Target axes.
        path: Image file.
        x: Left edge.
        y: Bottom edge.
        w: Width.
        h: Height.
    """
    im = Image.open(path).convert("RGB")
    ax.imshow(im, extent=(x, x + w, y, y + h), zorder=2, aspect="auto")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none",
                                ec=MUTED, lw=1, zorder=3))


def main() -> None:
    """Build and save the figure."""
    fig, ax = plt.subplots(figsize=(16, 7.4))
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.05, 7.4)
    ax.axis("off")

    # section bands
    for x0, x1, label, kind in [(1.75, 5.0, "BACKBONE · feature extraction", "backbone"),
                                (5.25, 10.75, "NECK · multi-scale fusion (FPN + PAN)", "neck"),
                                (11.0, 13.6, "HEAD · NMS-free", "head")]:
        fill, edge = COLORS[kind]
        ax.add_patch(FancyBboxPatch((x0, 0.6), x1 - x0, 6.2, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fill, ec="none", alpha=0.35, zorder=0))
        ax.text((x0 + x1) / 2, 6.98, label, ha="center", va="center", fontsize=11.5,
                fontweight="bold", color=edge)

    # input / output
    image(ax, ASSETS / "input.jpg", 0.1, 3.4, 1.4, 1.4)
    ax.text(0.8, 3.2, "Input frame\n640×640×3", ha="center", va="top", fontsize=9.5, color=INK)
    image(ax, ASSETS / "output.jpg", 14.0, 3.4, 1.85, 1.55)
    ax.text(14.92, 3.2, "Pothole boxes\n(x, y, w, h, score)\nno NMS step", ha="center", va="top",
            fontsize=9.5, color=INK)

    # backbone
    bx, bw = 1.9, 2.95
    block(ax, bx, ROW_Y["stem"], bw, "Conv 3×3, s2", "16 ch · 320×320", "backbone")
    block(ax, bx, ROW_Y["p2"], bw, "Conv s2 + C3k2", "64 ch · 160×160", "backbone")
    block(ax, bx, ROW_Y["p3"], bw, "Conv s2 + C3k2", "128 ch · 80×80 (P3, stride 8)", "backbone")
    block(ax, bx, ROW_Y["p4"], bw, "Conv s2 + C3k2", "128 ch · 40×40 (P4, stride 16)", "backbone")
    block(ax, bx, ROW_Y["p5"], bw, "Conv s2 + C3k2 + SPPF + C2PSA", "256 ch · 20×20 (P5, stride 32)", "backbone")
    arrow(ax, (0.8, 4.8), (bx, ROW_Y["stem"]), rad=-0.3)
    for a, b in [("stem", "p2"), ("p2", "p3"), ("p3", "p4"), ("p4", "p5")]:
        arrow(ax, (bx + bw / 2, ROW_Y[a] - BOX_H / 2), (bx + bw / 2, ROW_Y[b] + BOX_H / 2))

    # neck: FPN top-down
    fx, fw = 5.4, 2.55
    block(ax, fx, ROW_Y["p4"], fw, "Up ×2 + concat + C3k2", "128 ch · 40×40", "neck")
    block(ax, fx, ROW_Y["p3"], fw, "Up ×2 + concat + C3k2", "64 ch · 80×80", "neck")
    arrow(ax, (bx + bw, ROW_Y["p5"]), (fx + fw / 2, ROW_Y["p4"] - BOX_H / 2), color="#C77C1E", rad=0.25)
    arrow(ax, (fx + fw / 2, ROW_Y["p4"] + BOX_H / 2), (fx + fw / 2, ROW_Y["p3"] - BOX_H / 2),
          color="#C77C1E")
    arrow(ax, (bx + bw, ROW_Y["p4"]), (fx, ROW_Y["p4"]))
    arrow(ax, (bx + bw, ROW_Y["p3"]), (fx, ROW_Y["p3"]))
    ax.text(fx + fw / 2, 4.55, "FPN: deep meaning\nflows down to fine grids", ha="center",
            va="center", fontsize=8.5, color="#9A5B12", style="italic")

    # neck: PAN bottom-up
    px, pw = 8.1, 2.55
    block(ax, px, ROW_Y["p4"], pw, "Conv s2 + concat + C3k2", "128 ch · 40×40", "neck")
    block(ax, px, ROW_Y["p5"], pw, "Conv s2 + concat + C3k2", "256 ch · 20×20", "neck")
    arrow(ax, (fx + fw, ROW_Y["p3"]), (px + pw / 2, ROW_Y["p4"] + BOX_H / 2), color="#C77C1E", rad=-0.2)
    arrow(ax, (px + pw / 2, ROW_Y["p4"] - BOX_H / 2), (px + pw / 2, ROW_Y["p5"] + BOX_H / 2),
          color="#C77C1E")
    arrow(ax, (fx + fw, ROW_Y["p4"]), (px, ROW_Y["p4"]))
    arrow(ax, (bx + bw, ROW_Y["p5"] - 0.2), (px, ROW_Y["p5"] - 0.2))
    ax.text(px + pw / 2, 4.55, "PAN: precise location\nflows back up", ha="center", va="center",
            fontsize=8.5, color="#9A5B12", style="italic")

    # heads
    hx, hw = 11.1, 2.4
    for key, size, note in [("p3", "6,400 cells", "small"), ("p4", "1,600 cells", "medium"),
                            ("p5", "400 cells", "large / close")]:
        block(ax, hx, ROW_Y[key], hw, f"{key.upper()} head · {note}", f"{size} · box + class", "head")
    arrow(ax, (fx + fw, ROW_Y["p3"] + 0.12), (hx, ROW_Y["p3"] + 0.12), color="#2F8A4C")
    arrow(ax, (px + pw, ROW_Y["p4"]), (hx, ROW_Y["p4"]), color="#2F8A4C")
    arrow(ax, (px + pw, ROW_Y["p5"]), (hx, ROW_Y["p5"]), color="#2F8A4C")
    for key in ("p3", "p4", "p5"):
        arrow(ax, (hx + hw, ROW_Y[key]), (14.0, 4.15), color="#2F8A4C", rad=0.0)
    ax.text(hx + hw / 2, 5.25, "one box per pothole\n(one-to-one matching,\nno DFL, no NMS)",
            ha="center", va="center", fontsize=8.5, color="#1F6A38", style="italic")

    # numbered markers (explained on the next slide)
    marker(ax, bx + 0.05, ROW_Y["stem"] + 0.42, 1)    # pretrained CNN backbone
    marker(ax, fx + 0.05, ROW_Y["p4"] + 0.42, 2)      # multi-scale neck
    marker(ax, hx + 0.05, ROW_Y["p3"] + 0.42, 3)      # fine P3 grid for small potholes
    marker(ax, hx + 0.05, ROW_Y["p5"] + 0.42, 4)      # NMS-free one-stage head
    marker(ax, 0.3, 0.25, 5)                          # nano size
    ax.text(0.58, 0.25, "Whole model: 2.5M parameters · 5.9 GFLOPs at 640 px · 11.6 ms per frame on CPU "
            "· one forward pass, one class (pothole)", ha="left", va="center", fontsize=10.5,
            color=INK, fontweight="bold")
    ax.text(15.9, 5.6, "Channels: yolo26.yaml\n× 0.25 (n scale)",
            ha="right", va="center", fontsize=8, color=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}.png/.pdf")


if __name__ == "__main__":
    main()
