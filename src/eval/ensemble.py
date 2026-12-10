"""Cost-matched ensembles: do two small models beat one larger model at the same compute?

The cached predictions of the member runs (``outputs/eval/preds/{run_id}/{set}.npz``, written by
``evaluate.py``) are fused image by image, then scored exactly like a single run:

1. Fusion (weighted-boxes-fusion style): all members' boxes of an image are sorted by confidence;
   the highest unassigned box collects every unassigned box with IoU >= ``ensemble.iou``. The fused
   box is the confidence-weighted mean of the cluster. Its score depends on the fusion rule, from
   each member's highest confidence in the cluster (0 if the member has no box there):

   - ``or``   the highest of them: a box found by any one member keeps its confidence
              (fewest misses, most false alarms).
   - ``avg``  their mean: a box found by one of two members keeps half its confidence.
   - ``and``  their mean, but only clusters that every member contributes to are kept
              (fewest false alarms, most misses).

   At most ``max_det`` boxes per image are kept, the same cap as for single runs.
2. The confidence threshold is fixed where F1 is highest on the RDD val list (never on a test set),
   then mAP, P/R/F1 and COCO size AP are computed on every test set with ``evaluate.score``.

Cost of an ensemble = sum of its members' cost (params, GFLOPs, latency from ``speed.csv``): the
members run one after the other, so latency adds up.

Outputs (kept apart from the single-run results):
    ``outputs/results/ensemble.csv``   one row per ensemble replicate x test set
    ``outputs/tables/tab_ensemble.{csv,tex}``   seed mean +- std next to the single-model baselines
    ``outputs/figures/fig_ensemble.{png,pdf}``  accuracy vs cost, ensembles over single models

Usage:
    python -m src.eval.ensemble                 # every ensemble in configs/eval.yaml
    python -m src.eval.ensemble --force         # recompute although ensemble.csv exists
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval import aggregate as agg
from src.eval.evaluate import box_iou, score, size_ap
from src.utils.common import base_parser, load_config, project_path, setup_logging

log = logging.getLogger("ensemble")


def replicates(spec: dict[str, Any]) -> list[list[str]]:
    """Expand an ensemble entry of ``eval.yaml`` into replicates (lists of member run ids).

    Args:
        spec: ``{"runs": [[...], ...]}`` or ``{"configs": [...], "seeds": [...]}``.

    Returns:
        One list of run ids per replicate.
    """
    if "runs" in spec:
        return [list(r) for r in spec["runs"]]
    return [[f"{c}_s{s}" for c in spec["configs"]] for s in spec["seeds"]]


def config_of(run_id: str) -> str:
    """Strip the seed suffix (``yolo26n_rdd_640_s42`` -> ``yolo26n_rdd_640``).

    Args:
        run_id: Run id.

    Returns:
        Configuration name.
    """
    return re.sub(r"_s\d+$", "", run_id)


RULES = ("or", "avg", "and")


def fuse(
    parts: list[dict[str, np.ndarray]], iou_thr: float, max_det: int, rules: list[str]
) -> dict[str, dict[str, np.ndarray]]:
    """Fuse the predictions of several runs on the same image list (see module docstring).

    The clusters do not depend on the rule, so every rule is computed from one clustering.

    Args:
        parts: Cached arrays of each member (same images and ground truth).
        iou_thr: IoU at which boxes join a cluster.
        max_det: Boxes kept per image.
        rules: Fusion rules (subset of :data:`RULES`).

    Returns:
        Per rule, arrays in the ``evaluate.predict_set`` layout.

    Raises:
        ValueError: If the members were scored on different images or labels.
    """
    ref = parts[0]
    for p in parts[1:]:
        if not (np.array_equal(p["gt_box"], ref["gt_box"]) and np.array_equal(p["hw"], ref["hw"])):
            raise ValueError("Members differ in images or ground truth; re-run evaluate.py")
    n_mem = len(parts)
    box = np.concatenate([p["pred_box"].reshape(-1, 4) for p in parts])
    conf = np.concatenate([p["pred_conf"] for p in parts])
    img = np.concatenate([p["pred_img"] for p in parts]).astype(int)
    mem = np.concatenate([np.full(len(p["pred_conf"]), k) for k, p in enumerate(parts)])
    out: dict[str, dict[str, list]] = {
        r: {"pred_img": [], "pred_box": [], "pred_conf": []} for r in rules
    }
    order = np.argsort(img, kind="stable")
    bounds = np.searchsorted(img[order], np.arange(len(ref["hw"]) + 1))
    for i in range(len(ref["hw"])):
        idx = order[bounds[i] : bounds[i + 1]]
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(-conf[idx])]
        b, c, m = box[idx], conf[idx], mem[idx]
        iou = box_iou(b, b)
        free = np.ones(len(idx), bool)
        fb, best = [], []  # fused boxes; per cluster, each member's highest confidence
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
                s, keep = best_a.mean(1), (best_a > 0).all(1) if r == "and" else True
                keep = np.broadcast_to(keep, len(fb_a))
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
        r: {k: np.concatenate(v) if v else empty[k] for k, v in o.items()} | gt
        for r, o in out.items()
    }


def evaluate_ensemble(
    name: str, runs: list[str], preds: Path, sets: list[str], ecfg: dict
) -> list[dict[str, Any]]:
    """Fuse and score one replicate on the val list (threshold) and every test set.

    Args:
        name: Ensemble name.
        runs: Member run ids.
        preds: Prediction cache root.
        sets: Test-set ids.
        ecfg: Eval config.

    Returns:
        One row per test set (empty if a member's predictions are missing).
    """
    ens = ecfg["ensemble"]
    missing = [
        f"{r}/{s}" for r in runs for s in ["val", *sets] if not (preds / r / f"{s}.npz").exists()
    ]
    if missing:
        log.warning("[%s] skipped, no cached predictions for: %s", name, ", ".join(missing))
        return []

    rules = ens["fusions"]

    def fused(s: str) -> dict[str, dict[str, np.ndarray]]:
        parts = [dict(np.load(preds / r / f"{s}.npz")) for r in runs]
        return fuse(parts, ens["iou"], ens["max_det"], rules)

    thr = {r: score(p, None)["conf_thr"] for r, p in fused("val").items()}
    seeds = "+".join(r[len(config_of(r)) + 2 :] for r in runs)
    base = {"ensemble": name, "members": " + ".join(runs), "seeds": seeds}
    rows = []
    for s in sets:
        for rule, p in fused(s).items():
            m = score(p, thr[rule]) | size_ap(p)
            rows.append(base | {"fusion": rule, "testset": s} | m)
            log.info(
                "[%s %s %s] %-3s mAP50 %.3f  mAP50-95 %.3f  P %.3f  R %.3f",
                name,
                rule,
                seeds,
                s,
                m["mAP50"],
                m["mAP50_95"],
                m["P"],
                m["R"],
            )
    return rows


def ensemble_table(
    ens: pd.DataFrame, res: pd.DataFrame, spd: pd.DataFrame, ecfg: dict
) -> pd.DataFrame:
    """Seed mean +- std of every ensemble next to the single-model baselines, with summed cost.

    Args:
        ens: Rows of ``ensemble.csv``.
        res: Single-run results (``results.csv``).
        spd: Speed table.
        ecfg: Eval config.

    Returns:
        Display table indexed by name (baselines first).
    """
    single = res[res["precision"] == "fp32"]
    single = single[single["config"].isin(ecfg["ensemble"]["baselines"])]
    single = single.assign(name=single["config"], members=single["config"], fusion="—")
    ens = ens.assign(name=ens["ensemble"] + " (" + ens["fusion"] + ")")
    both = pd.concat([single, ens], ignore_index=True)
    eff = agg.efficiency_table(res, spd)
    cost_cols = [c for c in ["params_M", "GFLOPs_eff", "CPU FP32 ms", "GPU FP32 ms"] if c in eff]
    names = list(dict.fromkeys(both["name"]))
    a = both[both["testset"] == "A"].groupby("name")["mAP50_95"].agg(["mean", "std", "count"])
    a["std"] = a["std"].fillna(0.0)
    a50 = both[both["testset"] == "A"].groupby("name")["mAP50"].agg(["mean", "std", "count"])
    a50["std"] = a50["std"].fillna(0.0)

    def cost_of(configs: list[str]) -> dict[str, float]:
        return {c: sum(eff.loc[k, c] for k in configs if k in eff.index) for c in cost_cols}

    rows = {}
    for n in names:
        d = both[both["name"] == n]
        configs = [config_of(m) for m in d["members"].iloc[0].split(" + ")]
        r: dict[str, Any] = {"members": " + ".join(configs), "fusion": d["fusion"].iloc[0]}
        r["replicates"] = int(a.loc[n, "count"])
        for col, label in [
            ("mAP50", "mAP50"),
            ("mAP50_95", "mAP50-95"),
            ("P", "precision"),
            ("R", "recall"),
            ("F1", "F1"),
            ("AP_small", "AP_small"),
        ]:
            g = d[d["testset"] == "A"][col]
            r[f"{label} (A)"] = agg.pm(g.mean(), g.std() if len(g) > 1 else 0.0, len(g))
        for b in ecfg["ensemble"]["baselines"]:
            if n == b or b not in a.index:
                r[f"vs {b} (mAP50)"] = r[f"vs {b} (mAP50-95)"] = "—"
                continue
            x, y = a50.loc[n], a50.loc[b]
            r[f"vs {b} (mAP50)"] = agg.verdict(
                x["mean"],
                x["std"],
                int(x["count"]),
                y["mean"],
                y["std"],
                int(y["count"]),
                agg.cost_change(cost_of(configs), cost_of([b])),
            )
            if a.loc[n, "count"] < 2 or a.loc[b, "count"] < 2:
                r[f"vs {b} (mAP50-95)"] = "n<2"
            else:
                diff = a.loc[n, "mean"] - a.loc[b, "mean"]
                noise = a.loc[n, "std"] + a.loc[b, "std"]
                r[f"vs {b} (mAP50-95)"] = (
                    "n.s." if abs(diff) < noise else ("better" if diff > 0 else "worse")
                )
        for s in ["B1", "C", "D"]:
            g = d[d["testset"] == s]["mAP50"]
            r[f"mAP50 ({s})"] = round(g.mean(), 3) if len(g) else np.nan
        for c in cost_cols:
            r[c] = round(sum(eff.loc[k, c] for k in configs if k in eff.index), 3)
        rows[n] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def fig_ensemble(
    table: pd.DataFrame,
    res: pd.DataFrame,
    spd: pd.DataFrame,
    out: Path | None,
    metric: str = "mAP50",
) -> plt.Figure:
    """Ensembles against single models: accuracy vs cost, and precision vs recall on A.

    Colour = ensemble (members), marker = fusion rule; single models are grey dots.

    Args:
        table: Output of :func:`ensemble_table`.
        res: Single-run results.
        spd: Speed table.
        out: Save path stem, or ``None``.
        metric: Accuracy on the y axis of the cost panels, ``"mAP50"`` (headline) or
            ``"mAP50_95"``.

    Returns:
        Figure.
    """
    label = "mAP50-95" if metric == "mAP50_95" else metric
    acc_col = f"{label} (A)"
    eff = agg.efficiency_table(res, spd)
    eff[acc_col] = agg.seed_stats(res, metric, "A")["mean"]
    singles = res[(res["precision"] == "fp32") & (res["testset"] == "A")]
    pr = singles.groupby("config")[["P", "R"]].mean()

    def first(col: str) -> pd.Series:
        return table[col].str.split(" ").str[0].astype(float)

    mean, prec, rec = first(acc_col), first("precision (A)"), first("recall (A)")
    ens = table[table["fusion"] != "—"]
    groups = list(dict.fromkeys(n.rsplit(" (", 1)[0] for n in ens.index))
    colors = {g: plt.cm.tab10(k) for k, g in enumerate(groups)}
    markers = {"or": "^", "avg": "*", "and": "v"}
    panels = [c for c in ["GFLOPs_eff", "CPU FP32 ms"] if c in table] + ["PR"]
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.8), squeeze=False)
    for ax, x in zip(axes[0], panels, strict=True):
        if x == "PR":
            ax.scatter(pr["R"], pr["P"], color="0.6", s=25)
            for c, r in pr.iterrows():
                ax.annotate(
                    c,
                    (r["R"], r["P"]),
                    fontsize=6,
                    color="0.45",
                    xytext=(3, 3),
                    textcoords="offset points",
                )
            xv, yv = rec, prec
            ax.set_xlabel("recall on A (at the val-fixed threshold)")
            ax.set_ylabel("precision on A")
        else:
            ax.scatter(eff[x], eff[acc_col], color="0.6", s=25)
            for c, r in eff.iterrows():
                ax.annotate(
                    c,
                    (r[x], r[acc_col]),
                    fontsize=6,
                    color="0.45",
                    xytext=(3, 3),
                    textcoords="offset points",
                )
            xv, yv = table[x], mean
            ax.set_xlabel(x.replace("_eff", " (actual input, summed over members)"))
            ax.set_ylabel(f"{label} on A (seed mean)")
            ax.set_xscale("log")  # RT-DETR is ~10x the cost of the rest
        for n, r in ens.iterrows():
            g = n.rsplit(" (", 1)[0]
            ax.scatter(
                xv[n],
                yv[n],
                color=colors[g],
                marker=markers.get(r["fusion"], "o"),
                s=70,
                edgecolor="k",
                lw=0.4,
                zorder=3,
            )
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("Ensembles vs single models (ensemble cost = sum of members)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ax in axes[0]:
        agg.place_labels(ax)
    handles = [plt.Line2D([], [], color="0.6", marker="o", ls="", label="single model")]
    handles += [plt.Line2D([], [], color=colors[g], marker="s", ls="", label=g) for g in groups]
    handles += [
        plt.Line2D([], [], color="k", marker=mk, ls="", mfc="w", label=f"fusion: {r}")
        for r, mk in markers.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        fontsize=7,
        bbox_to_anchor=(0.5, -0.06),
        frameon=False,
    )
    agg.save_fig(fig, out)
    return fig


def main() -> None:
    """CLI entry point."""
    parser = base_parser(__doc__ or "")
    args = parser.parse_args()
    setup_logging("ensemble")
    ecfg = load_config("eval")
    sfx = "_quick" if args.quick else ""
    preds = project_path(ecfg["paths"]["preds"] + sfx)
    res, spd = agg.load(args.quick)
    out_f = project_path(ecfg["paths"]["results"]).with_name(f"ensemble{sfx}.csv")
    sets = list(ecfg["testsets"])
    if out_f.exists() and not args.force:
        log.info("%s exists - scores reused (use --force to recompute)", out_f)
        ens = pd.read_csv(out_f)
    else:
        rows = []
        for name, spec in ecfg["ensemble"]["sets"].items():
            for runs in replicates(spec):
                rows += evaluate_ensemble(name, runs, preds, sets, ecfg)
        if not rows:
            log.error("No ensemble could be scored: run `python -m src.eval.evaluate` first")
            return
        ens = pd.DataFrame(rows)
        if not args.dry_run:
            ens.to_csv(out_f, index=False)
            log.info("Wrote %s", out_f)
    table = ensemble_table(ens, res, spd, ecfg)
    log.info("Ensembles vs baselines:\n%s", table.to_string())
    if args.dry_run:
        return
    agg.save(table, f"tab_ensemble{sfx}", project_path(ecfg["paths"]["tables"]))
    fig_ensemble(table, res, spd, project_path(ecfg["paths"]["figures"]) / f"fig_ensemble{sfx}")


if __name__ == "__main__":
    main()
