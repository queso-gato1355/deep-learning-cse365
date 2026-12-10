"""Metric scoring from cached predictions (ported verbatim from the project's
``src/eval/evaluate.py`` and ``src/eval/ensemble.py``).

Every cached ``.npz`` holds flat arrays for one run on one image list:
``pred_img, pred_box, pred_conf`` (predictions) and ``gt_img, gt_box, hw``
(ground truth and original image sizes). All boxes are ``xyxy`` in original
pixels. Scoring needs only these arrays, so no images, dataset or GPU are
required and the numbers match the trained-model evaluation exactly.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np

IOUV = np.linspace(0.5, 0.95, 10)  # COCO IoU thresholds (mAP50 = first, mAP50-95 = mean)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of ``xyxy`` boxes, shape ``(len(a), len(b))``."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)
    area_b = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-7)


def match(p: dict[str, np.ndarray]) -> np.ndarray:
    """Mark each prediction correct/incorrect at IoU 0.50:0.95 (greedy matching)."""
    correct = np.zeros((len(p["pred_conf"]), len(IOUV)), bool)
    for i in range(len(p["hw"])):
        pi = np.flatnonzero(p["pred_img"] == i)
        gi = np.flatnonzero(p["gt_img"] == i)
        if not len(pi) or not len(gi):
            continue
        pi = pi[np.argsort(-p["pred_conf"][pi])]
        iou = box_iou(p["gt_box"][gi], p["pred_box"][pi])
        matched = np.zeros((len(gi), len(IOUV)), bool)
        for j in np.flatnonzero((iou >= IOUV[0]).any(0)):
            avail = np.where(matched, 0, iou[:, j, None])
            k = avail.argmax(0)
            ok = avail[k, range(len(IOUV))] >= IOUV
            correct[pi[j]] = ok
            matched[k, range(len(IOUV))] |= ok
    return correct


def score(p: dict[str, np.ndarray], conf_thr: float | None) -> dict[str, float]:
    """mAP and P/R/F1 at ``conf_thr`` (or at the F1-maximising threshold if None)."""
    from ultralytics.utils.metrics import ap_per_class

    tp = match(p)
    conf = p["pred_conf"]
    n_gt = len(p["gt_box"])
    res: dict[str, float] = {"n_img": len(p["hw"]), "n_gt": n_gt, "n_pred": len(conf)}
    if n_gt == 0 or len(conf) == 0:
        return res | {"mAP50": 0.0, "mAP50_95": 0.0, "P": 0.0, "R": 0.0, "F1": 0.0, "conf_thr": 0.0}
    out = ap_per_class(tp, conf, np.zeros(len(conf)), np.zeros(n_gt))
    ap, f1_curve, x = out[5], out[9], out[10]
    if conf_thr is None:
        conf_thr = float(x[f1_curve[0].argmax()])
    keep = conf >= conf_thr
    tpk = tp[keep, 0].sum()
    prec = tpk / max(keep.sum(), 1)
    rec = tpk / n_gt
    f1 = 2 * prec * rec / max(prec + rec, 1e-16)
    return res | {
        "mAP50": float(ap[0, 0]),
        "mAP50_95": float(ap[0].mean()),
        "P": float(prec),
        "R": float(rec),
        "F1": float(f1),
        "conf_thr": conf_thr,
    }


def size_ap(p: dict[str, np.ndarray]) -> dict[str, float]:
    """COCO AP50-95 for small/medium/large boxes (< 32^2, < 96^2, rest px).

    Needs ``pycocotools``; if it is unavailable the AP values are NaN but the
    ground-truth size counts are still returned, so the pipeline keeps running.
    """
    gt = p["gt_box"]
    wh = gt[:, 2:] - gt[:, :2]
    area = wh.prod(1)
    counts = {
        "n_small": int((area < 32**2).sum()),
        "n_medium": int(((area >= 32**2) & (area < 96**2)).sum()),
        "n_large": int((area >= 96**2).sum()),
    }
    nan = {"AP_small": np.nan, "AP_medium": np.nan, "AP_large": np.nan}
    if len(gt) == 0 or len(p["pred_conf"]) == 0:
        return counts | nan
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return counts | nan
    images = [{"id": i, "height": int(h), "width": int(w)} for i, (h, w) in enumerate(p["hw"])]
    anns = [
        {
            "id": k + 1,
            "image_id": int(i),
            "category_id": 1,
            "bbox": [float(b[0]), float(b[1]), float(s[0]), float(s[1])],
            "area": float(a),
            "iscrowd": 0,
        }
        for k, (i, b, s, a) in enumerate(zip(p["gt_img"], gt, wh, area))
    ]
    pw = p["pred_box"][:, 2:] - p["pred_box"][:, :2]
    dets = [
        {
            "image_id": int(i),
            "category_id": 1,
            "bbox": [float(b[0]), float(b[1]), float(s[0]), float(s[1])],
            "score": float(c),
        }
        for i, b, s, c in zip(p["pred_img"], p["pred_box"], pw, p["pred_conf"])
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1}]}
        coco.createIndex()
        ev = COCOeval(coco, coco.loadRes(dets), "bbox")
        ev.params.maxDets = [1, 10, 300]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = [float(v) if v >= 0 else np.nan for v in ev.stats[3:6]]
    return counts | {"AP_small": s[0], "AP_medium": s[1], "AP_large": s[2]}


def conf_threshold(val: dict[str, np.ndarray]) -> float:
    """A run's val-fixed confidence threshold (where F1 peaks on the val list)."""
    return score(val, None)["conf_thr"]


def fuse(parts: list[dict[str, np.ndarray]], iou_thr: float, max_det: int,
         rules: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Weighted-boxes-fusion of several members' predictions (ported from ensemble.py).

    Members' boxes on an image are clustered by IoU; the fused box is the
    confidence-weighted mean. Score per rule: ``or`` = max member conf,
    ``avg`` = mean, ``and`` = mean but only clusters every member contributes to.
    """
    ref = parts[0]
    for q in parts[1:]:
        if not (np.array_equal(q["gt_box"], ref["gt_box"]) and np.array_equal(q["hw"], ref["hw"])):
            raise ValueError("Ensemble members were scored on different images or labels")
    n_mem = len(parts)
    box = np.concatenate([q["pred_box"].reshape(-1, 4) for q in parts])
    conf = np.concatenate([q["pred_conf"] for q in parts])
    img = np.concatenate([q["pred_img"] for q in parts]).astype(int)
    mem = np.concatenate([np.full(len(q["pred_conf"]), k) for k, q in enumerate(parts)])
    out: dict[str, dict[str, list]] = {r: {"pred_img": [], "pred_box": [], "pred_conf": []} for r in rules}
    order = np.argsort(img, kind="stable")
    bounds = np.searchsorted(img[order], np.arange(len(ref["hw"]) + 1))
    for i in range(len(ref["hw"])):
        idx = order[bounds[i]:bounds[i + 1]]
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(-conf[idx])]
        b, c, m = box[idx], conf[idx], mem[idx]
        iou = box_iou(b, b)
        free = np.ones(len(idx), bool)
        fb, best = [], []
        for j in range(len(idx)):
            if not free[j]:
                continue
            cl = free & (iou[j] >= iou_thr)
            cl[j] = True
            free &= ~cl
            w = c[cl]
            fb.append((b[cl] * w[:, None]).sum(0) / w.sum())
            best.append([c[cl & (m == k)].max(initial=0.0) for k in range(n_mem)])
        fb_a, best_a = np.array(fb, np.float32), np.array(best, np.float32)
        for r in rules:
            if r == "or":
                s, keep = best_a.max(1), np.ones(len(fb_a), bool)
            else:
                s = best_a.mean(1)
                keep = (best_a > 0).all(1) if r == "and" else np.ones(len(fb_a), bool)
            k = np.flatnonzero(keep)
            k = k[np.argsort(-s[k])][:max_det]
            out[r]["pred_img"].append(np.full(len(k), i, np.int32))
            out[r]["pred_box"].append(fb_a[k])
            out[r]["pred_conf"].append(s[k])
    empty = {
        "pred_img": np.zeros(0, np.int32),
        "pred_box": np.zeros((0, 4), np.float32),
        "pred_conf": np.zeros(0, np.float32),
    }
    gt = {"gt_img": ref["gt_img"], "gt_box": ref["gt_box"], "hw": ref["hw"]}
    return {
        r: {k: (np.concatenate(v) if v else empty[k]) for k, v in o.items()} | gt
        for r, o in out.items()
    }
