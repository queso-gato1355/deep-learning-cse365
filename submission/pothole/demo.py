"""Live detection demo with the final model (the YOLO26-n 640+480 ensemble).

Loads the two member weights, runs real inference on the bundled sample frames
(CPU is enough), fuses the boxes exactly as in the experiments, draws ground
truth (yellow) and predictions (red), and saves an annotated grid plus the
per-frame images. The pre-rendered combined dashcam demo video is copied next to
them.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from . import paths, scoring  # noqa: E402

# Final model = average-fusion ensemble of these two single runs (one seed).
MEMBERS = [("yolo26n_rdd_640_s42", 640), ("yolo26n_rdd_480_s42", 480)]
YELLOW, RED = "#ffd400", "#ff3b30"


def _device() -> str:
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _read_gt(label: Path, w: int, h: int) -> np.ndarray:
    """YOLO-format label file -> ``(n, 4)`` xyxy pixel boxes."""
    if not label.exists():
        return np.zeros((0, 4), np.float32)
    boxes = []
    for line in label.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(boxes, np.float32) if boxes else np.zeros((0, 4), np.float32)


def _predict_member(weights: Path, imgsz: int, images: list[Path], dev: str):
    """Run one member and return per-image lists of (boxes xyxy, confidences)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    res = model.predict([str(p) for p in images], imgsz=imgsz, conf=0.001, iou=0.7,
                        max_det=300, device=dev, verbose=False)
    return [(r.boxes.xyxy.cpu().numpy().astype(np.float32),
             r.boxes.conf.cpu().numpy().astype(np.float32)) for r in res]


def _ensemble_threshold(ecfg: dict) -> float:
    """The ensemble's val-fixed confidence threshold, from the cached member val preds."""
    runs = [r for r, _ in MEMBERS]
    try:
        parts = [dict(np.load(paths.PREDS / r / "val.npz")) for r in runs]
    except FileNotFoundError:
        return 0.25
    avg = scoring.fuse(parts, ecfg["ensemble"]["iou"], ecfg["ensemble"]["max_det"], ["avg"])["avg"]
    return scoring.score(avg, None)["conf_thr"]


def run_demo() -> dict:
    """Run the final-model demo; returns a small summary dict for the report."""
    import cv2

    ecfg = paths.eval_config()
    img_dir = paths.SAMPLES / "images"
    lbl_dir = paths.SAMPLES / "labels"
    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if not images:
        return {"ok": False, "reason": "no sample images bundled"}

    dev = _device()
    iou, max_det = ecfg["ensemble"]["iou"], ecfg["ensemble"]["max_det"]
    thr = _ensemble_threshold(ecfg)

    # Run both members, then fuse per image with the average rule.
    per_member = {imgsz: _predict_member(paths.weights_path(rid), imgsz, images, dev)
                  for rid, imgsz in MEMBERS}

    paths.REPORT_DEMO.mkdir(parents=True, exist_ok=True)
    n = len(images)
    ncol = 4
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
    total_det = 0
    for i, path in enumerate(images):
        im = cv2.imdecode(np.fromfile(str(path), np.uint8), 1)
        h, w = im.shape[:2]
        # build the two-member arrays for this single image and fuse
        parts = []
        for _, imgsz in MEMBERS:
            b, c = per_member[imgsz][i]
            parts.append({
                "pred_img": np.zeros(len(c), np.int32), "pred_box": b.reshape(-1, 4),
                "pred_conf": c, "gt_img": np.zeros(0, np.int32),
                "gt_box": np.zeros((0, 4), np.float32), "hw": np.array([[h, w]], np.int32)})
        avg = scoring.fuse(parts, iou, max_det, ["avg"])["avg"]
        keep = avg["pred_conf"] >= thr
        pred = avg["pred_box"][keep]
        gt = _read_gt(lbl_dir / f"{path.stem}.txt", w, h)
        total_det += len(pred)

        # save individual annotated frame
        vis = im.copy()
        for x1, y1, x2, y2 in gt.astype(int):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 212, 255), 2)
        for x1, y1, x2, y2 in pred.astype(int):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (48, 59, 255), 2)
        cv2.imencode(".jpg", vis)[1].tofile(str(paths.REPORT_DEMO / f"{path.stem}_detected.jpg"))

        ax = axes[i // ncol][i % ncol]
        ax.imshow(im[:, :, ::-1])
        for x1, y1, x2, y2 in gt:
            ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=YELLOW, lw=1.8))
        for x1, y1, x2, y2 in pred:
            ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=RED, lw=1.8))
        ax.set_title(f"{path.stem}  —  {len(pred)} det", fontsize=9)
        ax.axis("off")
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles = [plt.Line2D([], [], color=YELLOW, lw=3, label="Ground truth"),
               plt.Line2D([], [], color=RED, lw=3, label="Model prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Final model (YOLO26-n 640+480 ensemble) on sample frames  —  device: {dev}", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    grid = paths.REPORT_FIGURES / "fig_demo_detections.png"
    fig.savefig(grid, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # copy the pre-rendered combined dashcam demo video
    video_out = None
    src_video = paths.DEMO_SRC / "demo_combined.mp4"
    if src_video.exists():
        import shutil

        video_out = paths.REPORT_DEMO / "demo_combined.mp4"
        shutil.copyfile(src_video, video_out)

    return {"ok": True, "device": dev, "threshold": round(float(thr), 3), "n_images": n,
            "total_detections": total_det, "grid": grid, "video": video_out}
