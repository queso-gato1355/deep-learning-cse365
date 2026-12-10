"""mAP50 (test set A) against inference cost, one panel per changed factor.

Writes two figures with the same four panels (model size, input size + road crop, knowledge
distillation, ensembles), one with GFLOPs and one with CPU FP32 latency on the x axis:
``outputs/figures/fig_map50_vs_gflops.{png,pdf}`` and ``fig_map50_vs_cpu.{png,pdf}``.

Reads ``outputs/results/{results,ensemble,speed}.csv`` and ``outputs/tables/tab_ensemble.csv``.
A point is "better"/"worse" than the baseline when the mean difference exceeds the sum of both
seed standard deviations (the rule of ``src/eval/aggregate.py``); one-seed points are hollow.

Usage: ``python report/build_map50_cost_figures.py``
"""

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "outputs" / "results"
FIG = ROOT / "outputs" / "figures"
BASE = "yolo26n_rdd_640"
C1, C2, C3, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
BETTER, WORSE = "#1f6fd1", "#d93a3b"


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
    """Collect mAP50 mean/std on test set A and CPU/GFLOPs cost per configuration.

    Returns:
        ``{name: {"m": mean, "sd": std or None, "gf": GFLOPs, "cpu": ms}}``.
    """
    acc: dict[str, list[float]] = defaultdict(list)
    for r in read(RES / "results.csv"):
        if r["testset"] == "A" and r["precision"] == "fp32" and not r["tag"]:
            acc[r["config"]].append(float(r["mAP50"]))
    for r in read(RES / "ensemble.csv"):
        if r["testset"] == "A" and r["fusion"] == "avg":
            acc["ens:" + r["ensemble"]].append(float(r["mAP50"]))
    cost = {}
    for r in read(RES / "speed.csv"):
        if r["device"] == "cpu" and r["precision"] == "fp32":
            cost[r["config"]] = (float(r["gflops_eff"]), float(r["total_ms"]))
    for r in read(ROOT / "outputs" / "tables" / "tab_ensemble.csv"):
        name = r[""].rsplit(" (", 1)
        if len(name) == 2 and name[1] == "avg)":
            cost["ens:" + name[0]] = (float(r["GFLOPs_eff"]), float(r["CPU FP32 ms"]))
    out = {}
    for k, v in acc.items():
        if k in cost:
            sd = st.stdev(v) if len(v) > 1 else None
            out[k] = {"m": st.mean(v), "sd": sd, "gf": cost[k][0], "cpu": cost[k][1]}
    return out


def verdict(p: dict, b: dict) -> str:
    """Significance of a point against the baseline.

    Args:
        p: Point record.
        b: Baseline record.

    Returns:
        "better", "worse", "n.s." or "1 seed".
    """
    if p["sd"] is None:
        return "1 seed"
    d, thr = p["m"] - b["m"], p["sd"] + b["sd"]
    return "better" if d > thr else "worse" if -d > thr else "n.s."


# panel title -> list of series; a series is (legend label, color, marker, [(key, point label)])
PANELS = [
    ("1. Model size and family (input 640)", [
        ("yolo26  n → s", C1, "o", [(BASE, "yolo26n", (10, -16)), ("yolo26s_rdd_640", "yolo26s")]),
        ("yolov8  n → s", C2, "s", [("yolov8n_rdd_640", "yolov8n"), ("yolov8s_rdd_640", "yolov8s")]),
        ("RT-DETR-L", C3, "D", [("rtdetr-l_rdd_640", "RT-DETR-L")]),
    ]),
    ("2. Input size and road crop (yolo26n)", [
        ("input size 320 → 960", C1, "o", [("yolo26n_rdd_320", "320", (4, -20)), ("yolo26n_rdd_480", "480", (-10, 0)),
                                          (BASE, "640", (10, -16)), ("yolo26n_rdd_960", "960")]),
        ("road crop (bottom 60%, 640)", C2, "s", [("yolo26n_crop60_640", "crop60")]),
    ]),
    ("3. Knowledge distillation (teacher yolo26s)", [
        ("student yolo26n + KD", C2, "^", [("yolo26n_rdd_640_kd-yolo26s", "n + KD", (10, 14))]),
        ("teacher yolo26s", GRAY, "o", [("yolo26s_rdd_640", "teacher s")]),
    ]),
    ("4. Ensembles of two models (avg fusion)", [
        ("ensemble", C2, "^", [("ens:yolo26n_480+320", "n480+n320", (-10, 0)),
                               ("ens:yolo26n_640+480", "n640+n480", (-12, 0)),
                               ("ens:yolov8n+yolo26n", "v8n+26n", (10, 16)),
                               ("ens:yolo26n_s42+s43", "n s42+s43", (6, -24))]),
        ("single models (members / cost-matched)", GRAY, "o",
         [("yolo26n_rdd_320", "n320"), ("yolo26n_rdd_480", "n480", (-10, 0)),
          ("yolov8n_rdd_640", "v8n"), ("yolo26s_rdd_640", "yolo26s")]),
    ]),
]
LINES = {"yolo26  n → s", "yolov8  n → s", "input size 320 → 960"}


def draw(data: dict, xkey: str, xlabel: str, out: Path) -> None:
    """Draw the four panels for one cost axis and save PNG + PDF.

    Args:
        data: Output of :func:`load`.
        xkey: "gf" or "cpu".
        xlabel: X axis label.
        out: Output path without extension.
    """
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.5), sharey=True)
    b = data[BASE]
    xs = [p[xkey] for p in data.values()]
    for ax, (title, series) in zip(axes.flat, PANELS):
        ax.axhspan(b["m"] - b["sd"], b["m"] + b["sd"], color="#000", alpha=0.05, lw=0)
        ax.axhline(b["m"], color="#333", ls="--", lw=1)
        for label, color, marker, pts in series:
            pts = [(t[0], t[1], t[2] if len(t) > 2 else (8, -2)) for t in pts if t[0] in data]
            if label in LINES:
                ax.plot([data[k][xkey] for k, _, _ in pts], [data[k]["m"] for k, _, _ in pts],
                        color=color, lw=1.5, alpha=0.7, zorder=1)
            for i, (k, name, off) in enumerate(pts):
                p = data[k]
                one = p["sd"] is None
                ax.errorbar(p[xkey], p["m"], yerr=p["sd"] or 0, fmt=marker, ms=8, color=color,
                            mfc="white" if one else color, mec=color, mew=1.6, capsize=3, lw=1,
                            zorder=3, label=label if i == 0 else None)
                v = "base" if k == BASE else verdict(p, b)
                tag = {"better": "▲ better", "worse": "▼ worse", "n.s.": "n.s.",
                       "1 seed": "1 seed", "base": "baseline"}[v]
                col = {"better": BETTER, "worse": WORSE}.get(v, "#555")
                ax.annotate(f"{name}  {p['m']:.3f}\n{tag}", (p[xkey], p["m"]),
                            xytext=off, textcoords="offset points", fontsize=8, color=col,
                            va="center", ha="right" if off[0] < 0 else "left")
        ax.plot(b[xkey], b["m"], marker="*", ms=17, color="#111", zorder=4, ls="none",
                label="baseline yolo26n@640")
        ax.set_xscale("log")
        ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200) if min(xs) * 0.75 <= t <= max(xs) * 2.2]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlim(min(xs) * 0.75, max(xs) * 2.2)
        ax.set_ylim(0.44, 0.63)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(color="#e7e7e7", lw=0.8, which="both")
        ax.set_axisbelow(True)
        ax.legend(loc="lower right" if title.startswith("4.") else "upper left", fontsize=8.5, frameon=False)
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel("mAP50 on test set A")
    fig.text(0.5, 0.005,
             "Mean of seeds 42/43, whisker = seed std; hollow marker = one seed. Gray band = "
             "baseline ± its seed std. better / worse = difference larger than the sum of both "
             "seed stds. Ensemble cost = sum of both members.",
             ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out.with_suffix(".png"), dpi=160)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    """Build both figures."""
    data = load()
    draw(data, "gf", "Inference cost: GFLOPs (log scale)", FIG / "fig_map50_vs_gflops")
    draw(data, "cpu", "Inference cost: CPU FP32 latency per image, batch 1 (ms, log scale)",
         FIG / "fig_map50_vs_cpu")


if __name__ == "__main__":
    main()
