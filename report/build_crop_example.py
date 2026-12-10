"""Road-crop example for the slides: the same RDD frame through the base model and the crop model.

Cuts the "final prediction" panel out of the existing layer-by-layer figures
(``outputs/figures/layers``) for China_MotorBike_000127: the full-frame base model finds the
distant pothole, the bottom-60% crop model never sees it (the box sits in the cut-off top).
No test images are needed, so this runs on the local machine.

Run from the repo root: ``python report/build_crop_example.py``.
Writes ``outputs/figures/fig_crop_example.{png,pdf}``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LAYERS = ROOT / "outputs" / "figures" / "layers"
OUT = ROOT / "outputs" / "figures" / "fig_crop_example"
IMAGE = "China_MotorBike_000127"
PANEL = (1064, 808, 1373, 1117)  # "final prediction" panel in the 1725x1132 layer figures
KEEP = 0.6  # the crop keeps the bottom 60% of the frame
POTHOLE = [(83, 62), (83, 4)]  # ground-truth box centre in each panel (pixels)


def panel(config: str) -> Image.Image:
    """Cut the final-prediction panel of one configuration.

    Args:
        config: Run configuration, e.g. ``yolo26n_rdd_640``.

    Returns:
        The panel image.
    """
    return Image.open(LAYERS / f"fig_layers_{config}_{IMAGE}.png").convert("RGB").crop(PANEL)


def main() -> None:
    """Draw base vs crop side by side and save PNG and PDF."""
    base, crop = panel("yolo26n_rdd_640"), panel("yolo26n_crop60_640")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.3))
    for ax, img, title, color in [
        (axes[0], base, "Full frame (base): pothole found", "#1a7f37"),
        (axes[1], crop, "Bottom-60% crop: pothole cut off, missed", "#c0392b"),
    ]:
        ax.imshow(img)
        ax.set_title(title, fontsize=12, color=color, pad=6)
        ax.axis("off")
    h, w = base.size[1], base.size[0]
    cut = (1 - KEEP) * h
    axes[0].add_patch(Rectangle((0, 0), w, cut, color="black", alpha=0.45, lw=0, zorder=2))
    axes[0].axhline(cut, color="white", ls="--", lw=1.5)
    axes[0].text(w * 0.97, cut * 0.88, "removed by the crop", color="white", ha="right",
                 va="center", fontsize=11, fontweight="bold")
    for ax, (x, y) in zip(axes, POTHOLE, strict=True):  # ring the pothole in both frames
        ax.add_patch(Circle((x, y), 16, fill=False, ec="#ff3b30", lw=2.2))
    fig.text(0.5, 0.02, "RDD val image China_MotorBike_000127; green box = ground truth "
             "(found), yellow = ground truth (missed).", ha="center", fontsize=8.5, color="#555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=220, bbox_inches="tight")
    print("wrote", OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
