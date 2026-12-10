"""Phase 3 aggregation: seed mean +- std tables, robustness drops, efficiency table and figures.

Figures: Pareto (accuracy, mAP50, miss rate vs cost), robustness, FP16 vs FP32 (accuracy and GPU
latency), AP by pothole size, and learning curves (from ``outputs/runs/*/results.csv``).

Inputs: ``outputs/results/results.csv`` (``evaluate.py``) and ``outputs/results/speed.csv``
(``speed.py``). Outputs: ``outputs/tables/tab_*.{csv,tex}``, ``outputs/figures/fig_*.{pdf,png}``.

Runs of tagged experiments (e.g. E6 ``aug``) are not part of any table or figure here; their results
live in ``results_{tag}.csv`` and are compared with their untagged configuration by ``variants.py``.

Statistical rule (stated in the report): a configuration whose mean differs from the anchor
(``configs/eval.yaml: anchor``) by less than the sum of the two seed standard deviations is marked
"n.s." (not significant). With fewer than two seeds on either side no mark can be given ("n<2").
The headline verdict is on mAP50 (``vs anchor (mAP50)``, see :func:`verdict`): a gain beyond the
noise reads "better"; anything else is reported with how much compute it saves (or costs), because
a lever that does not raise accuracy is only worth its cost reduction.

Usage:
    python -m src.eval.aggregate
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.common import base_parser, load_config, project_path, setup_logging

log = logging.getLogger("aggregate")
SETS = ["A", "B1", "B2", "B3", "C", "D"]
ORDER = [  # efficiency-ladder order used in every table
    "yolov8n_rdd_640",
    "yolov8s_rdd_640",
    "yolo26n_rdd_640",
    "yolo26s_rdd_640",
    "yolo26n_rdd_960",
    "yolo26n_rdd_480",
    "yolo26n_rdd_320",
    "yolo26n_crop60_640",
    "yolo26n-p2_rdd_640",
    "yolo26n-p2_crop60_640",
    "yolo26n_rdd_640_kd-yolo26s",
    "rtdetr-l_rdd_640",
]


def load(quick: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the per-run results and the speed table.

    Args:
        quick: Read the ``*_quick.csv`` files.

    Returns:
        ``(results, speed)``; ``speed`` is empty if not measured yet.
    """
    p = load_config("eval")["paths"]
    sfx = "_quick" if quick else ""
    res_f = project_path(p["results"])
    spd_f = project_path(p["speed"])
    res = pd.read_csv(res_f.with_name(res_f.stem + sfx + ".csv"))
    spd_f = spd_f.with_name(spd_f.stem + sfx + ".csv")
    spd = pd.read_csv(spd_f) if spd_f.exists() else pd.DataFrame()
    return res, spd


def order_key(configs: pd.Index) -> pd.Index:
    """Sort key placing configurations in efficiency-ladder order (unknown ones last).

    Args:
        configs: Configuration names.

    Returns:
        Integer positions.
    """
    return pd.Index([ORDER.index(c) if c in ORDER else len(ORDER) for c in configs])


def seed_stats(
    res: pd.DataFrame, metric: str, testset: str, precision: str = "fp32"
) -> pd.DataFrame:
    """Mean, std and seed count of ``metric`` per configuration on one test set.

    Args:
        res: Per-run results.
        metric: Column, e.g. ``mAP50_95``.
        testset: Test-set id.
        precision: ``fp32`` or ``fp16``.

    Returns:
        DataFrame indexed by configuration with ``mean``, ``std``, ``n``.
    """
    d = res[(res["testset"] == testset) & (res["precision"] == precision)]
    g = d.groupby("config")[metric].agg(["mean", "std", "count"]).rename(columns={"count": "n"})
    g["std"] = g["std"].fillna(0.0)
    return g.sort_index(key=order_key)


def ns_mark(stats: pd.DataFrame, anchor: str) -> pd.Series:
    """Apply the "difference < sum of stds" rule against the anchor configuration.

    Args:
        stats: Output of :func:`seed_stats`.
        anchor: Anchor configuration.

    Returns:
        ``""`` (difference exceeds the noise), ``"n.s."``, ``"n<2"`` or ``"anchor"``.
    """
    if anchor not in stats.index:
        return pd.Series("no anchor", index=stats.index)
    a = stats.loc[anchor]
    out = {}
    for c, r in stats.iterrows():
        if c == anchor:
            out[c] = "anchor"
        elif r["n"] < 2 or a["n"] < 2:
            out[c] = "n<2"
        else:
            out[c] = "n.s." if abs(r["mean"] - a["mean"]) < r["std"] + a["std"] else ""
    return pd.Series(out)


def pm(mean: float, std: float, n: int, digits: int = 3) -> str:
    """Format ``mean +- std`` (or just the mean for a single seed).

    Args:
        mean: Mean.
        std: Standard deviation.
        n: Seeds.
        digits: Decimals.

    Returns:
        Formatted string.
    """
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if n > 1 else f"{mean:.{digits}f}"


COST_COLS = {"GFLOPs_eff": "GFLOPs", "CPU FP32 ms": "CPU"}


def cost_change(cost: dict[str, float], ref: dict[str, float]) -> str:
    """Relative cost of a configuration against a reference, e.g. ``"-44% GFLOPs, -27% CPU"``.

    Args:
        cost: Cost per column of :data:`COST_COLS` (missing or NaN entries are skipped).
        ref: Reference cost, same keys.

    Returns:
        Comma-separated changes, ``"same cost"`` if every change is under 1%, or ``""``.
    """
    parts, same = [], True
    for col, label in COST_COLS.items():
        c, r = cost.get(col, np.nan), ref.get(col, np.nan)
        if pd.isna(c) or pd.isna(r) or r == 0:
            continue
        pct = 100 * (c - r) / r
        same &= abs(pct) < 1
        parts.append(f"{pct:+.0f}% {label}")
    if not parts:
        return ""
    return "same cost" if same else ", ".join(parts)


def verdict(
    mean: float, std: float, n: int, ref_mean: float, ref_std: float, ref_n: int, cost: str = ""
) -> str:
    """Seed-noise verdict that reports a gain as such and pairs anything else with its cost.

    A gain beyond the noise (sum of both seed stds) is ``"better (+0.044)"``. A non-significant
    or negative difference is only worth it if it saves compute, so it is followed by the cost
    change, e.g. ``"n.s. (-0.018); -44% GFLOPs, -27% CPU"``.

    Args:
        mean: Seed mean of the configuration.
        std: Seed std of the configuration.
        n: Number of seeds of the configuration.
        ref_mean: Seed mean of the reference.
        ref_std: Seed std of the reference.
        ref_n: Number of seeds of the reference.
        cost: Output of :func:`cost_change` (may be empty).

    Returns:
        Verdict label.
    """
    diff = mean - ref_mean
    if n < 2 or ref_n < 2:
        head = f"n<2 ({diff:+.3f})"
    elif diff > std + ref_std:
        return f"better ({diff:+.3f})"
    else:
        head = f"{'n.s.' if abs(diff) < std + ref_std else 'worse'} ({diff:+.3f})"
    return f"{head}; {cost}" if cost else head


def accuracy_table(res: pd.DataFrame, anchor: str, eff: pd.DataFrame | None = None) -> pd.DataFrame:
    """Test set A accuracy per configuration (mean +- std over seeds) with verdicts.

    ``vs anchor (mAP50)`` is the headline verdict (see :func:`verdict`); with ``eff`` the
    non-gains carry their cost change against the anchor. ``vs anchor (mAP50-95)`` keeps the
    plain n.s. mark for reference.

    Args:
        res: Per-run results.
        anchor: Anchor configuration.
        eff: Output of :func:`efficiency_table` for the cost change, or ``None``.

    Returns:
        Display table.
    """
    cols = {"mAP50": "mAP50", "mAP50_95": "mAP50-95", "F1": "F1", "AP_small": "AP_small"}
    out = pd.DataFrame()
    for m, name in cols.items():
        s = seed_stats(res, m, "A")
        out[name] = [pm(r["mean"], r["std"], int(r["n"])) for _, r in s.iterrows()]
        out.index = s.index
        if m == "mAP50" and anchor in s.index:
            a = s.loc[anchor]
            ref = eff.loc[anchor].to_dict() if eff is not None and anchor in eff.index else {}
            marks = {}
            for c, r in s.iterrows():
                if c == anchor:
                    marks[c] = "anchor"
                    continue
                cost = eff.loc[c].to_dict() if eff is not None and c in eff.index else {}
                marks[c] = verdict(
                    r["mean"],
                    r["std"],
                    int(r["n"]),
                    a["mean"],
                    a["std"],
                    int(a["n"]),
                    cost_change(cost, ref),
                )
            out["vs anchor (mAP50)"] = pd.Series(marks)
        if m == "mAP50_95":
            out["seeds"] = s["n"].astype(int)
            out["vs anchor (mAP50-95)"] = ns_mark(s, anchor)
    return out


def robustness_table(res: pd.DataFrame) -> pd.DataFrame:
    """Mean mAP50 on every test set plus relative drops.

    ``drop(X) = (mAP50_A - mAP50_X) / mAP50_A`` for B1-B3 and C; the real-rain drop is C -> D.

    Args:
        res: Per-run results.

    Returns:
        Table indexed by configuration.
    """
    d = res[res["precision"] == "fp32"]
    per_run = d.pivot_table(index=["config", "run_id"], columns="testset", values="mAP50")
    for x in ["B1", "B2", "B3", "C"]:
        if x in per_run and "A" in per_run:
            per_run[f"drop_{x}"] = (per_run["A"] - per_run[x]) / per_run["A"]
    if "C" in per_run and "D" in per_run:
        per_run["drop_C→D"] = (per_run["C"] - per_run["D"]) / per_run["C"]
    t = per_run.groupby("config").mean()
    cols = [c for c in SETS if c in t] + [c for c in t if c.startswith("drop")]
    return t[cols].sort_index(key=order_key)


def missed_table(res: pd.DataFrame) -> pd.DataFrame:
    """Potholes not found (false negatives) per configuration and test set, averaged over seeds.

    Counted at each run's val-fixed confidence threshold and IoU 0.5: ``n_gt * (1 - recall)``.

    Args:
        res: Per-run results.

    Returns:
        Table indexed by configuration with ``{set}_total``, ``{set}_missed``, ``{set}_missed_pct``.
    """
    d = res[res["precision"] == "fp32"].copy()
    d["missed"] = (d["n_gt"] * (1 - d["R"])).round()
    out = {}
    for s in SETS:
        g = d[d["testset"] == s].groupby("config")[["n_gt", "missed"]].mean()
        if not g.empty:
            out[f"{s}_total"] = g["n_gt"].astype(int)
            out[f"{s}_missed"] = g["missed"]
            out[f"{s}_missed_pct"] = (100 * g["missed"] / g["n_gt"]).round(1)
    return pd.DataFrame(out).sort_index(key=order_key)


def efficiency_table(res: pd.DataFrame, spd: pd.DataFrame) -> pd.DataFrame:
    """Cost (params, effective GFLOPs, latency) next to accuracy, incl. the FP16 accuracy change.

    Args:
        res: Per-run results.
        spd: Speed table.

    Returns:
        Table indexed by configuration.
    """
    a32 = seed_stats(res, "mAP50_95", "A")
    t = pd.DataFrame({"mAP50-95 (A)": a32["mean"]})
    t["params_M"] = res.groupby("config")["params_M"].first()
    fp16 = res[(res["testset"] == "A") & (res["precision"] == "fp16")]
    if not fp16.empty:
        f = fp16.groupby("config")["mAP50_95"].mean()
        t["ΔmAP50-95 FP16"] = f - t["mAP50-95 (A)"]
    if not spd.empty:
        t["GFLOPs_eff"] = spd.groupby("config")["gflops_eff"].first()
        for (dev, prec), g in spd.groupby(["device", "precision"]):
            t[f"{dev.upper()} {prec.upper()} ms"] = g.set_index("config")["total_ms"]
    return t.sort_index(key=order_key)


def missing(res: pd.DataFrame) -> pd.DataFrame:
    """Planned run x test-set combinations that have no result yet.

    Args:
        res: Per-run results.

    Returns:
        ``run_id``, ``exp``, ``testset`` rows (empty when complete).
    """
    from src.train.train import plan_runs

    exps = list(load_config("experiments")["experiments"])
    have = set(zip(res["run_id"], res["testset"], strict=True))
    rows = [
        {"run_id": r.run_id, "exp": r.exp, "testset": s}
        for r in plan_runs(exps, None, None)
        if not r.tag  # tagged runs live in results_{tag}.csv (src/eval/variants.py)
        for s in SETS
        if (r.run_id, s) not in have
    ]
    return pd.DataFrame(rows, columns=["run_id", "exp", "testset"])


def save(df: pd.DataFrame, name: str, tables: Path, floatfmt: str = "%.3f") -> None:
    """Write a table as CSV and LaTeX (booktabs).

    Args:
        df: Table.
        name: File stem.
        tables: Output folder.
        floatfmt: Float format for LaTeX.
    """
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / f"{name}.csv")
    (tables / f"{name}.tex").write_text(
        df.to_latex(float_format=floatfmt, escape=True, na_rep="--"), encoding="utf-8"
    )


def place_labels(ax: plt.Axes) -> None:
    """Move each point label to the spot around its point that overlaps other labels the least.

    Args:
        ax: Axes whose texts are offset-point annotations.
    """
    ax.figure.canvas.draw()
    placed = [ax.get_legend().get_window_extent()] if ax.get_legend() else []
    spots = [("left", (3, 3)), ("left", (6, -3)), ("left", (3, -10)), ("right", (-6, -3))]

    def cost(t: plt.Annotation, ha: str, xy: tuple[int, int]) -> float:
        t.set_ha(ha)
        t.set_position(xy)
        b = t.get_window_extent()
        inter = [b.intersection(b, p) for p in placed]
        outside = b.x0 < ax.bbox.x0 or b.x1 > ax.bbox.x1 or b.y0 < ax.bbox.y0
        return sum(i.width * i.height for i in inter if i) + 1e6 * outside

    for t in sorted(ax.texts, key=lambda t: -t.xy[1]):
        ha, xy = min(spots, key=lambda s: cost(t, *s))
        cost(t, ha, xy)  # apply the chosen spot
        placed.append(t.get_window_extent())


def fig_pareto(
    eff: pd.DataFrame,
    out: Path | None = None,
    metric: str = "mAP50-95",
    lower_better: bool = False,
) -> plt.Figure:
    """Accuracy or errors (``metric`` on A) vs GFLOPs, GPU FP16 latency and CPU latency.

    Args:
        eff: Output of :func:`efficiency_table`, with a ``"{metric} (A)"`` column.
        out: Save path stem (``.pdf`` and ``.png``), or ``None``.
        metric: Metric on the y axis.
        lower_better: The metric counts errors, so the Pareto front runs along the bottom.

    Returns:
        Figure.
    """
    y = f"{metric} (A)"
    xs = [c for c in ["GFLOPs_eff", "GPU FP16 ms", "CPU FP32 ms"] if c in eff] or ["params_M"]
    fig, axes = plt.subplots(1, len(xs), figsize=(5 * len(xs), 4), squeeze=False)
    for ax, x in zip(axes[0], xs, strict=True):
        d = eff.dropna(subset=[x, y]).sort_values(x)
        ax.scatter(d[x], d[y], s=40, zorder=3)
        for c, r in d.iterrows():
            ax.annotate(c, (r[x], r[y]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        front, best = [], -np.inf  # Pareto front: cheaper and at least as accurate
        sign = -1 if lower_better else 1
        for _, r in d.iterrows():
            if sign * r[y] > best:
                front.append((r[x], r[y]))
                best = sign * r[y]
        if front:
            ax.step(
                *zip(*front, strict=True),
                where="post",
                color="tab:red",
                lw=1,
                alpha=0.6,
                label="Pareto front",
            )
        ax.set_xlabel(x.replace("_eff", " (actual input)"))
        ax.set_ylabel(f"{metric} on A")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right" if lower_better else "lower right")
    fig.tight_layout()
    for ax in axes[0]:
        place_labels(ax)
    if out:
        for ext in ("pdf", "png"):
            fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    return fig


def fig_robustness(rob: pd.DataFrame, out: Path | None = None) -> plt.Figure:
    """mAP50 across rain levels (A -> B1 -> B2 -> B3) with C and D as separate markers.

    Args:
        rob: Output of :func:`robustness_table`.
        out: Save path stem, or ``None``.

    Returns:
        Figure.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    levels = [c for c in ["A", "B1", "B2", "B3"] if c in rob]
    for i, (c, r) in enumerate(rob.iterrows()):
        color = plt.cm.tab20(i % 20)
        ax.plot(range(len(levels)), r[levels], marker="o", color=color, label=c, lw=1.2)
        for j, s in enumerate([s for s in ["C", "D"] if s in rob]):
            ax.scatter(len(levels) + 0.5 + j, r[s], color=color, marker="s^"[j], s=30)
    ticks = ["clear (A)", "drizzle (B1)", "heavy (B2)", "torrential (B3)"][: len(levels)]
    extra = [s for s in ["MWPD normal (C)", "MWPD rain (D)"] if s[-2] in rob]
    ax.set_xticks(list(range(len(levels))) + [len(levels) + 0.5 + j for j in range(len(extra))])
    ax.set_xticklabels(ticks + extra, rotation=20, fontsize=8)
    ax.set_ylabel("mAP50")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    if out:
        for ext in ("pdf", "png"):
            fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    return fig


def save_fig(fig: plt.Figure, out: Path | None) -> None:
    """Save a figure as PDF and PNG.

    Args:
        fig: Figure.
        out: Save path stem, or ``None`` (not saved).
    """
    if out:
        for ext in ("pdf", "png"):
            fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")


def run_tag(run_dir: Path) -> str | None:
    """Experiment tag of a run folder (``run_meta.json``; None if untagged or unfinished).

    Args:
        run_dir: ``outputs/runs/{run_id}``.

    Returns:
        The tag, e.g. ``"aug"``, or None.
    """
    f = run_dir / "run_meta.json"
    return json.loads(f.read_text(encoding="utf-8")).get("tag") if f.exists() else None


def load_curves(runs_dir: Path, tag: str | None = None) -> pd.DataFrame:
    """Read the per-epoch Ultralytics logs (``results.csv``) of untagged or tagged runs.

    Args:
        runs_dir: ``outputs/runs``.
        tag: None for the main runs, or an experiment tag (e.g. ``"aug"``) for only those runs.

    Returns:
        Long table with ``config``, ``seed``, ``epoch`` and the logged columns (empty if none).
    """
    frames = []
    for f in sorted(runs_dir.glob("*/results.csv")):
        config, seed = f.parent.name.rsplit("_s", 1)
        if not seed.isdigit() or run_tag(f.parent) != tag:
            continue
        d = pd.read_csv(f)
        d.columns = d.columns.str.strip()
        frames.append(d.assign(config=config, seed=int(seed)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fig_learning_curves(
    curves: pd.DataFrame, anchor: str, out: Path | None = None
) -> plt.Figure | None:
    """Training curves: val mAP50-95 of every model, anchor train/val loss, distillation.

    Panels: (1) val mAP50-95 per epoch, lowest seed of each configuration; (2) train vs val box
    loss of the anchor, every seed (a growing gap would mean overfitting); (3) the distilled
    student against the anchor (same student, no teacher) and the teacher, every seed.
    Runs end at different epochs because of early stopping (``patience`` in ``train.yaml``).

    Args:
        curves: Output of :func:`load_curves`.
        anchor: Anchor configuration.
        out: Save path stem, or ``None``.

    Returns:
        Figure, or ``None`` without curves.
    """
    if curves.empty:
        log.warning("No outputs/runs/*/results.csv found - learning curves skipped")
        return None
    m = "metrics/mAP50-95(B)"
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    ax = axes[0]
    configs = sorted(curves["config"].unique(), key=lambda c: order_key(pd.Index([c]))[0])
    for i, c in enumerate(configs):
        d = curves[curves["config"] == c]
        d = d[d["seed"] == d["seed"].min()]
        ax.plot(
            d["epoch"], d[m], color=plt.cm.tab20(i % 20), lw=1.4 if c == anchor else 0.9, label=c
        )
    ax.set_title("Validation mAP50-95 (lowest seed of each model)", fontsize=9)
    ax.set_ylabel("val mAP50-95")
    ax.legend(fontsize=6, ncol=2, loc="lower right")

    ax = axes[1]
    d = curves[curves["config"] == anchor]
    for k, (seed, g) in enumerate(d.groupby("seed")):
        ls = ["-", "--", ":"][k % 3]
        ax.plot(g["epoch"], g["train/box_loss"], color="tab:blue", ls=ls, label=f"train s{seed}")
        ax.plot(g["epoch"], g["val/box_loss"], color="tab:orange", ls=ls, label=f"val s{seed}")
    ax.set_title(f"Box loss of the anchor ({anchor})", fontsize=9)
    ax.set_ylabel("box loss")
    ax.legend(fontsize=7)

    ax = axes[2]
    kd = [c for c in configs if "_kd-" in c]
    teachers = []  # yolo26n_rdd_640_kd-yolo26s -> yolo26s_rdd_640
    for c in kd:
        student, teacher = c.split("_kd-")
        teachers.append(f"{teacher}_{student.split('_', 1)[1]}")
    trio = [anchor, *kd, *dict.fromkeys(teachers)]
    colors = {c: col for c, col in zip(trio, ["tab:blue", "tab:red", "tab:green"], strict=False)}
    for c in [c for c in trio if c in configs]:
        for k, (seed, g) in enumerate(curves[curves["config"] == c].groupby("seed")):
            ax.plot(
                g["epoch"],
                g[m],
                color=colors.get(c, "0.5"),
                ls=["-", "--", ":"][k % 3],
                lw=1,
                label=f"{c} s{seed}",
            )
    ax.set_title("Knowledge distillation: student vs same model alone vs teacher", fontsize=9)
    ax.set_ylabel("val mAP50-95")
    ax.legend(fontsize=6)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig(fig, out)
    return fig


def fig_fp16(
    res: pd.DataFrame, eff: pd.DataFrame, out: Path | None = None, metric: str = "mAP50"
) -> plt.Figure | None:
    """Reduced precision: FP32 vs FP16 accuracy on A (seed mean) and GPU latency (batch 1).

    Args:
        res: Per-run results.
        eff: Output of :func:`efficiency_table`.
        out: Save path stem, or ``None``.
        metric: Accuracy column, ``"mAP50"`` (headline) or ``"mAP50_95"``.

    Returns:
        Figure, or ``None`` without FP16 results.
    """
    label = "mAP50-95" if metric == "mAP50_95" else metric
    s16 = seed_stats(res, metric, "A", "fp16")
    if s16.empty:
        log.warning("No FP16 results - FP16 figure skipped")
        return None
    s32 = seed_stats(res, metric, "A").loc[s16.index]
    configs, x, w = list(s16.index), np.arange(len(s16)), 0.38
    has_speed = {"GPU FP32 ms", "GPU FP16 ms"} <= set(eff)
    fig, axes = plt.subplots(1, 1 + has_speed, figsize=(6.5 * (1 + has_speed), 4.2), squeeze=False)
    ax = axes[0][0]
    ax.bar(x - w / 2, s32["mean"], w, yerr=s32["std"], label="FP32", color="tab:blue", capsize=2)
    ax.bar(x + w / 2, s16["mean"], w, yerr=s16["std"], label="FP16", color="tab:orange", capsize=2)
    for i, c in enumerate(configs):
        d = s16.loc[c, "mean"] - s32.loc[c, "mean"]
        top = max(s32.loc[c, "mean"] + s32.loc[c, "std"], s16.loc[c, "mean"] + s16.loc[c, "std"])
        ax.text(i, top + 0.004, f"{1000 * d:+.1f}", ha="center", fontsize=6)
    ax.set_ylabel(f"{label} on A (seed mean ± std)")
    ax.set_title(f"{label}: (FP16 - FP32) x 1000 above each pair", fontsize=9)
    if has_speed:
        ax = axes[0][1]
        t = eff.loc[configs, ["GPU FP32 ms", "GPU FP16 ms"]]
        ax.bar(x - w / 2, t["GPU FP32 ms"], w, label="FP32", color="tab:blue")
        ax.bar(x + w / 2, t["GPU FP16 ms"], w, label="FP16", color="tab:orange")
        for i, (_, r) in enumerate(t.iterrows()):
            ratio = r["GPU FP32 ms"] / r["GPU FP16 ms"]
            top = r[["GPU FP32 ms", "GPU FP16 ms"]].max()
            ax.text(
                i,
                top + 0.2,
                f"x{ratio:.2f}",
                ha="center",
                fontsize=6,
                color="tab:green" if ratio > 1 else "tab:red",
            )
        ax.set_ylabel("GPU ms / image (batch 1)")
        ax.set_title("Speed: FP32 / FP16 above each pair (>1 = FP16 faster)", fontsize=9)
    for ax in axes[0]:
        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=35, ha="right", fontsize=7)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)  # headroom for the legend
        ax.legend(fontsize=7, loc="upper left", ncol=2)
    fig.tight_layout()
    save_fig(fig, out)
    return fig


def fig_ap_by_size(res: pd.DataFrame, out: Path | None = None) -> plt.Figure:
    """AP50-95 on A per COCO size (small < 32², medium, large >= 96² px), seed mean ± std.

    Args:
        res: Per-run results.
        out: Save path stem, or ``None``.

    Returns:
        Figure.
    """
    sizes = {"AP_small": "small", "AP_medium": "medium", "AP_large": "large"}
    stats = {k: seed_stats(res, k, "A") for k in sizes}
    configs = list(stats["AP_small"].index)
    x, w = np.arange(len(configs)), 0.27
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for k, (col, name) in enumerate(sizes.items()):
        s = stats[col].loc[configs]
        ax.bar(
            x + (k - 1) * w,
            s["mean"],
            w,
            yerr=s["std"],
            capsize=2,
            label=name,
            color=["#9ecae1", "#4292c6", "#08519c"][k],
        )
    a = res[(res["testset"] == "A") & (res["precision"] == "fp32")]
    counts = ", ".join(f"{v} {int(a[f'n_{v}'].iloc[0])}" for v in sizes.values()) if len(a) else ""
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("AP50-95 on A (seed mean ± std)")
    ax.set_title(f"AP by pothole size on A (potholes: {counts})", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, title="COCO size", title_fontsize=7)
    fig.tight_layout()
    save_fig(fig, out)
    return fig


def main() -> None:
    """CLI entry point."""
    parser = base_parser(__doc__ or "")
    args = parser.parse_args()
    setup_logging("aggregate")
    ecfg = load_config("eval")
    res, spd = load(args.quick)
    tables = project_path(ecfg["paths"]["tables"])
    figs = project_path(ecfg["paths"]["figures"])
    figs.mkdir(parents=True, exist_ok=True)
    sfx = "_quick" if args.quick else ""
    eff = efficiency_table(res, spd)
    acc = accuracy_table(res, ecfg["anchor"], eff)
    rob = robustness_table(res)
    missed = missed_table(res)
    log.info("Accuracy on A:\n%s", acc.to_string())
    log.info("Robustness (mAP50, drops):\n%s", rob.round(3).to_string())
    log.info("Efficiency:\n%s", eff.round(3).to_string())
    if args.dry_run:
        return
    save(acc, f"tab_accuracy{sfx}", tables)
    save(rob, f"tab_robustness{sfx}", tables)
    save(eff, f"tab_efficiency{sfx}", tables)
    fig_pareto(eff, figs / f"fig_pareto{sfx}")
    eff50 = eff.assign(**{"mAP50 (A)": seed_stats(res, "mAP50", "A")["mean"]})
    fig_pareto(eff50, figs / f"fig_pareto_mAP50{sfx}", metric="mAP50")
    fig_robustness(rob, figs / f"fig_robustness{sfx}")
    save(missed, f"tab_missed{sfx}", tables)
    eff_miss = eff.assign(**{"Miss rate (%) (A)": missed["A_missed_pct"]})
    fig_pareto(eff_miss, figs / f"fig_miss_rate{sfx}", "Miss rate (%)", lower_better=True)
    fig_fp16(res, eff, figs / f"fig_fp16{sfx}")
    fig_ap_by_size(res, figs / f"fig_ap_by_size{sfx}")
    if not args.quick:  # quick runs live in a separate folder and are pipeline checks only
        runs = project_path(load_config("data")["paths"]["runs"])
        fig_learning_curves(load_curves(runs), ecfg["anchor"], figs / "fig_learning_curves")
    plt.close("all")
    miss = missing(res)
    miss.to_csv(project_path(ecfg["paths"]["results"]).with_name(f"missing{sfx}.csv"), index=False)
    if miss.empty:
        log.info("Phase 3 complete: every planned run x test set has a result")
    else:
        log.warning(
            "%d run x test-set results missing (%d runs), see missing%s.csv:\n%s",
            len(miss),
            miss["run_id"].nunique(),
            sfx,
            miss.groupby(["exp", "run_id"]).size().to_string(),
        )


if __name__ == "__main__":
    main()
