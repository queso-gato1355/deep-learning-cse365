"""Pareto-style mAP50 vs cost figures, split by the goal of the change.

* ``cut``: changes that reduce inference cost and try to keep the baseline accuracy
  (input 480 / 320, road crop).
* ``raise``: changes that try to raise accuracy while adding as little cost as possible
  (KD, strong augmentation, all ensembles, P2 layer, bigger input / model).

Each is drawn against GFLOPs and against CPU FP32 latency, giving four files
``outputs/figures/fig_pareto_{cut,raise}_{gflops,cpu}.{png,pdf}``. Blue circles are single models
of the baseline family, orange markers are the changes; the dashed blue line is the Pareto front
of the single models and the solid orange line the front once the changes are added.
``fig_pareto_combined_{gflops,cpu}`` puts both groups in one chart: lower front = single models
and cost cuts, upper front = with the accuracy-raising changes, the gap between them shaded.

Usage: ``python report/build_pareto_figures.py``
"""

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "outputs" / "results"
FIG = ROOT / "outputs" / "figures"
BASE = "yolo26n_rdd_640"
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#1a1a1a", "#666666"


def read(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into dict rows.

    Args:
        path: CSV path.

    Returns:
        Rows as dicts.
    """
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load() -> dict[str, dict[str, float | None]]:
    """mAP50 on test set A (mean, std over seeds) and cost (GFLOPs, CPU ms) per configuration.

    Returns:
        ``{key: {"m": mean, "sd": std or None, "gf": GFLOPs, "cpu": ms}}``.
    """
    acc: dict[str, list[float]] = defaultdict(list)
    for r in read(RES / "results.csv"):
        if r["testset"] == "A" and r["precision"] == "fp32" and not r["tag"]:
            acc[r["config"]].append(float(r["mAP50"]))
    for r in read(RES / "results_aug.csv"):
        if r["testset"] == "A" and r["precision"] == "fp32":
            acc["aug"].append(float(r["mAP50"]))
    for r in read(RES / "ensemble.csv"):
        if r["testset"] == "A" and r["fusion"] == "avg":
            acc["ens:" + r["ensemble"]].append(float(r["mAP50"]))
    cost = {}
    for r in read(RES / "speed.csv"):
        if r["device"] == "cpu" and r["precision"] == "fp32":
            cost[r["config"]] = (float(r["gflops_eff"]), float(r["total_ms"]))
    cost["aug"] = cost[BASE]  # training-only change: same network as the baseline
    for r in read(ROOT / "outputs" / "tables" / "tab_ensemble.csv"):
        name = r[""].rsplit(" (", 1)
        if len(name) == 2 and name[1] == "avg)":
            cost["ens:" + name[0]] = (float(r["GFLOPs_eff"]), float(r["CPU FP32 ms"]))
    return {
        k: {"m": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else None,
            "gf": cost[k][0], "cpu": cost[k][1]}
        for k, v in acc.items() if k in cost
    }


def verdict(p: dict, b: dict) -> str:
    """Significance against the baseline: difference beyond the sum of both seed stds.

    Args:
        p: Point record.
        b: Baseline record.

    Returns:
        Short tag for the label.
    """
    if p is b:
        return "baseline"
    if p["sd"] is None:
        return "1 seed"
    d, thr = p["m"] - b["m"], p["sd"] + b["sd"]
    return "better" if d > thr else "worse" if -d > thr else "n.s."


def tag(p: dict, b: dict, xkey: str) -> str:
    """Label tag: a gain reads "better"; anything else also states the cost change on ``xkey``.

    A change that does not raise accuracy is only worth what it saves, so its label carries the
    cost relative to the baseline, e.g. "n.s., -44% GFLOPs".

    Args:
        p: Point record.
        b: Baseline record.
        xkey: Cost key of the chart ("gf" or "cpu").

    Returns:
        Text for the label, empty for the baseline itself.
    """
    v = verdict(p, b)
    if v in ("baseline", "better"):
        return "" if v == "baseline" else f"  ({v})"
    pct = 100 * (p[xkey] - b[xkey]) / b[xkey]
    unit = "GFLOPs" if xkey == "gf" else "CPU"
    cost = "same cost" if abs(pct) < 6 else f"{pct:+.0f}% {unit}".replace("-", "−")
    return f"  ({v}, {cost})"


# key -> label; per-figure label offsets (points) are given as {key: (dx, dy)} per axis
CUT = {
    "title": "Cut the cost, keep the accuracy",
    "single": {BASE: "n@640 (base)", "yolo26n_rdd_480": "n@480", "yolo26n_rdd_320": "n@320"},
    "change": {"yolo26n_crop60_640": "road crop 60%"},
}
RAISE = {
    "title": "Raise the accuracy, add as little cost as possible",
    "single": {BASE: "n@640 (base)", "yolo26n_rdd_960": "n@960", "yolo26s_rdd_640": "yolo26s",
               "rtdetr-l_rdd_640": "RT-DETR-L"},
    "change": {"yolo26n_rdd_640_kd-yolo26s": "n@640 + KD", "aug": "n@640 + E6 aug",
               "yolo26n-p2_rdd_640": "n@640 + P2", "ens:yolo26n_480+320": "ens 480+320",
               "ens:yolo26n_640+480": "ens 640+480",
               "ens:yolo26n_s42+s43": "ens s42+s43", "ens:yolov8n+yolo26n": "ens v8n+26n"},
}
OFFSETS = {
    ("cut", "gf"): {"yolo26n_crop60_640": (8, -14), "ens:yolo26n_480+320": (8, 8), "yolo26n_rdd_320": (8, -14)},
    ("cut", "cpu"): {"yolo26n_crop60_640": (8, -14), "ens:yolo26n_480+320": (8, 8), "yolo26n_rdd_320": (8, -14)},
    ("raise", "gf"): {"yolo26n_rdd_640_kd-yolo26s": (8, -14), "aug": (8, 10),
                      BASE: (-8, -14), "ens:yolo26n_640+480": (-8, 10),
                      "ens:yolo26n_s42+s43": (6, -14), "ens:yolov8n+yolo26n": (8, 8),
                      "yolo26n-p2_rdd_640": (8, -12), "yolo26s_rdd_640": (8, -12),
                      "yolo26n_rdd_960": (8, -14), "rtdetr-l_rdd_640": (-10, 12),
                      "ens:yolo26n_480+320": (-8, 10)},
    ("raise", "cpu"): {"yolo26n_rdd_640_kd-yolo26s": (8, -14), "aug": (8, 12),
                       BASE: (-8, -14), "ens:yolo26n_640+480": (-8, 10),
                       "ens:yolo26n_s42+s43": (6, -16), "ens:yolov8n+yolo26n": (8, 10),
                       "yolo26n-p2_rdd_640": (8, -12), "yolo26s_rdd_640": (8, -26),
                       "yolo26n_rdd_960": (8, -12), "rtdetr-l_rdd_640": (-10, 12),
                       "ens:yolo26n_480+320": (-8, -12)},
}


def front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Upper-left Pareto front (cheaper and more accurate is better).

    Args:
        points: (cost, accuracy) pairs.

    Returns:
        Front points sorted by cost.
    """
    out, best = [], -1.0
    for x, y in sorted(points, key=lambda p: (p[0], -p[1])):
        if y > best:
            out.append((x, y))
            best = y
    return out


def draw(data: dict, spec: dict, name: str, xkey: str, xlabel: str) -> None:
    """Draw one Pareto chart and save PNG + PDF.

    Args:
        data: Output of :func:`load`.
        spec: CUT or RAISE.
        name: "cut" or "raise" (file name and offsets).
        xkey: "gf" or "cpu".
        xlabel: X axis label.
    """
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 6.2))
    b = data[BASE]
    single = {k: v for k, v in spec["single"].items() if k in data}
    change = {k: v for k, v in spec["change"].items() if k in data}
    offs = OFFSETS.get((name, xkey), {})

    ax.axhspan(b["m"] - b["sd"], b["m"] + b["sd"], color="#000", alpha=0.045, lw=0)
    ax.axhline(b["m"], color="#999", lw=1, ls=":")
    left = name == "cut"  # the baseline is the right-most point there
    ax.text(0.005 if left else 0.995, b["m"] + 0.0015, f"baseline {b['m']:.3f} ± seed std",
            transform=ax.get_yaxis_transform(), ha="left" if left else "right", va="bottom",
            fontsize=9, color=MUTED)

    sf = front([(data[k][xkey], data[k]["m"]) for k in single])
    lf = front([(data[k][xkey], data[k]["m"]) for k in {**single, **change}])
    ax.plot(*zip(*lf), color=ORANGE, lw=2.2, zorder=2, label="Front with the changes")
    ax.plot(*zip(*sf), color=BLUE, lw=2, ls=(0, (5, 3)), zorder=2, label="Single-model front")

    def put(k: str, label: str, color: str, marker: str) -> None:
        p = data[k]
        hollow = p["sd"] is None
        ax.plot(p[xkey], p["m"], marker=marker, ms=10 if marker != "^" else 11, color=color,
                mfc="white" if hollow else color, mec="white" if not hollow else color,
                mew=1.5 if not hollow else 2, ls="none", zorder=4)
        dx, dy = offs.get(k, (8, 8))
        ax.annotate(f"{label}  {p['m']:.3f}{tag(p, b, xkey)}", (p[xkey], p["m"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=9.5, color=INK,
                    ha="right" if dx < 0 else "left", va="center", zorder=5)

    for k, label in single.items():
        put(k, label, BLUE, "o")
    for k, label in change.items():
        put(k, label, ORANGE, "^")
    ax.plot([], [], "o", color=BLUE, ms=9, label="Single models")
    ax.plot([], [], "^", color=ORANGE, ms=10, label="Changes" + (" (cost-cutting)" if name == "cut"
                                                              else " (accuracy-raising)"))
    ax.plot([], [], "o", mfc="white", mec=MUTED, mew=1.5, ls="none", label="One seed (hollow)")

    xs = [data[k][xkey] for k in {**single, **change}]
    ys = [data[k]["m"] for k in {**single, **change}]
    ax.set_xscale("log")
    ax.set_xlim(min(xs) / (4.5 if name == "raise" else 1.9), max(xs) * 1.9)
    ax.set_ylim(min(ys) - 0.012, max(ys) + 0.014)
    ticks = [t for t in (1, 2, 3, 5, 10, 20, 30, 50, 100, 200) if min(xs) / (3.0 if name == "raise" and xkey == "gf" else 1.9) <= t <= max(xs) * 1.9]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.grid(color="#e7e7e7", lw=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel("mAP50 (test set A)", color=MUTED)
    ax.set_title(spec["title"], loc="left", fontsize=13)
    if name == "cut":  # keep the bottom free for the crop / 320 labels
        ax.legend(loc="center right", bbox_to_anchor=(1, 0.45), fontsize=9, frameon=False)
    else:  # the top right is empty above the single-model front
        ax.legend(loc="upper right", fontsize=9, frameon=False)
    fig.text(0.01, 0.01,
             "Mean of seeds 42/43. (better / worse / n.s.) vs the baseline: difference beyond the "
             "sum of both seed stds;\nnon-gains also show their cost change. Ensembles: avg fusion, "
             "cost = sum of both members.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out = FIG / f"fig_pareto_{name}_{'gflops' if xkey == 'gf' else 'cpu'}"
    fig.savefig(out.with_suffix(".png"), dpi=170)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


COMBINED_OFFSETS = {
    "gf": {"yolo26n_rdd_320": (8, -14), "yolo26n_crop60_640": (8, -14), "yolo26n_rdd_480": (8, -10),
           BASE: (-8, -14), "yolo26n_rdd_640_kd-yolo26s": (8, -14), "aug": (8, 10),
           "yolo26n-p2_rdd_640": (8, -12), "ens:yolo26n_480+320": (-8, 10),
           "ens:yolo26n_640+480": (-8, 10), "ens:yolo26n_s42+s43": (6, -14),
           "ens:yolov8n+yolo26n": (8, 8), "yolo26s_rdd_640": (8, -26), "yolo26n_rdd_960": (8, -12),
           "rtdetr-l_rdd_640": (-8, 12)},
    "cpu": {"yolo26n_rdd_320": (8, -14), "yolo26n_crop60_640": (8, -14), "yolo26n_rdd_480": (-8, 10),
            BASE: (-8, -14), "yolo26n_rdd_640_kd-yolo26s": (8, -14), "aug": (8, 12),
            "yolo26n-p2_rdd_640": (8, -12), "ens:yolo26n_480+320": (-8, -12),
            "ens:yolo26n_640+480": (-8, 10), "ens:yolo26n_s42+s43": (6, -16),
            "ens:yolov8n+yolo26n": (8, 10), "yolo26s_rdd_640": (8, -26), "yolo26n_rdd_960": (8, -12),
            "rtdetr-l_rdd_640": (-8, 12)},
}


def interp_log(f: list[tuple[float, float]], x: float) -> float | None:
    """Value of a front polyline at x, interpolating linearly in log(x).

    Args:
        f: Front points sorted by x.
        x: Query cost.

    Returns:
        Interpolated accuracy, or None left of the front.
    """
    if x < f[0][0]:
        return None
    for (x0, y0), (x1, y1) in zip(f, f[1:]):
        if x0 <= x <= x1:
            t = (np.log(x) - np.log(x0)) / (np.log(x1) - np.log(x0))
            return y0 + t * (y1 - y0)
    return f[-1][1]


def draw_combined(data: dict, xkey: str, xlabel: str) -> None:
    """Both groups in one chart: lower front (single models + cost cuts), upper front (+ raises).

    Args:
        data: Output of :func:`load`.
        xkey: "gf" or "cpu".
        xlabel: X axis label.
    """
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    b = data[BASE]
    single = {**CUT["single"], **RAISE["single"]}
    cut = CUT["change"]
    raise_ = RAISE["change"]
    groups = [(single, BLUE, "o", "Single models"), (cut, AQUA, "D", "Cost-cutting change (crop)"),
              (raise_, ORANGE, "^", "Accuracy-raising changes")]
    offs = COMBINED_OFFSETS[xkey]

    ax.axhspan(b["m"] - b["sd"], b["m"] + b["sd"], color="#000", alpha=0.045, lw=0)
    ax.axhline(b["m"], color="#999", lw=1, ls=":")
    ax.text(0.995, b["m"] + 0.0015, f"baseline {b['m']:.3f} ± seed std",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=9, color=MUTED)

    pts = lambda keys: [(data[k][xkey], data[k]["m"]) for k in keys if k in data]  # noqa: E731
    lo = front(pts({**single, **cut}))
    up = front(pts({**single, **cut, **raise_}))
    x0, x1 = max(lo[0][0], up[0][0]), min(lo[-1][0], up[-1][0])
    xs_fill = np.exp(np.linspace(np.log(x0), np.log(x1), 300))
    y_lo = np.array([interp_log(lo, x) for x in xs_fill])
    y_up = np.array([interp_log(up, x) for x in xs_fill])
    ax.fill_between(xs_fill, y_lo, np.maximum(y_up, y_lo), color=ORANGE, alpha=0.13, lw=0,
                    label="Lift from the accuracy-raising changes", zorder=1)
    ax.plot(*zip(*lo), color=BLUE, lw=2, ls=(0, (5, 3)), zorder=2,
            label="Lower front: single models + cost cuts")
    shared = 0  # draw the upper front only from where it leaves the lower one
    while shared + 1 < len(up) and up[shared + 1] in lo:
        shared += 1
    ax.plot(*zip(*up[shared:]), color=ORANGE, lw=2.4, zorder=2,
            label="Upper front: with accuracy-raising changes")

    for keys, color, marker, _ in groups:
        for k, label in keys.items():
            if k not in data:
                continue
            p = data[k]
            hollow = p["sd"] is None
            ax.plot(p[xkey], p["m"], marker=marker, ms=11 if marker == "^" else 9.5, color=color,
                    mfc="white" if hollow else color, mec=color if hollow else "white",
                    mew=2 if hollow else 1.5, ls="none", zorder=4)
            dx, dy = offs.get(k, (8, 8))
            ax.annotate(f"{label}  {p['m']:.3f}{tag(p, b, xkey)}", (p[xkey], p["m"]), xytext=(dx, dy),
                        textcoords="offset points", fontsize=9.5, color=INK,
                        ha="right" if dx < 0 else "left", va="center", zorder=5)
    for _, color, marker, label in groups:
        ax.plot([], [], marker, color=color, ms=10, ls="none", label=label)
    ax.plot([], [], "o", mfc="white", mec=MUTED, mew=1.5, ls="none", label="One seed (hollow)")

    xs = [x for x, _ in pts({**single, **cut, **raise_})]
    lo_x, hi_x = min(xs) / 1.9, max(xs) * 1.9
    ax.set_xscale("log")
    ax.set_xlim(lo_x, hi_x)
    ax.set_ylim(0.46, 0.607)
    ticks = [t for t in (1, 2, 3, 5, 10, 20, 30, 50, 100, 200) if lo_x <= t <= hi_x]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.grid(color="#e7e7e7", lw=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel("mAP50 (test set A)", color=MUTED)
    ax.set_title("Accuracy vs cost: what cutting the cost loses, what the changes gain",
                 loc="left", fontsize=13)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.text(0.01, 0.01,
             "Mean of seeds 42/43. (better / worse / n.s.) vs the baseline: difference beyond the "
             "sum of both seed stds; non-gains also show their cost change. Ensembles: avg fusion, "
             "cost = sum of both members.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = FIG / f"fig_pareto_combined_{'gflops' if xkey == 'gf' else 'cpu'}"
    fig.savefig(out.with_suffix(".png"), dpi=170)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    """Build the four split charts and the two combined ones."""
    data = load()
    gx, cx = "GFLOPs (log scale, inference cost)", "CPU FP32 latency per image, batch 1 (ms, log scale)"
    for spec, name in ((CUT, "cut"), (RAISE, "raise")):
        draw(data, spec, name, "gf", gx)
        draw(data, spec, name, "cpu", cx)
    draw_combined(data, "gf", gx)
    draw_combined(data, "cpu", cx)


if __name__ == "__main__":
    main()
