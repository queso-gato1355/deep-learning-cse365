"""Tagged experiments (training-only changes, e.g. E6 stronger augmentation) vs their base config.

A tagged experiment (``tag`` in ``configs/experiments.yaml``) changes only how a configuration is
trained, so its network, cost and test protocol equal those of the untagged configuration:
``yolo26n_rdd_640_aug`` is compared with ``yolo26n_rdd_640`` (the anchor). Its runs are evaluated
by ``evaluate.py`` like any other run but written to ``outputs/results/results_{tag}.csv``, so no
main table, figure or analysis (aggregate, common_misses, threshold, miss_examples, ensemble)
changes when they are added.

Comparison: seed mean +- std of both configurations, and the paired difference (variant - base,
same seed, so the same initial head weights and data order before the change). The verdict uses
the report's rule: "n.s." when ``|mean difference| < std(base) + std(variant)``.

Outputs (per tag):
    ``outputs/tables/tab_{tag}.{csv,tex}``   every metric of A plus mAP50 on B1-B3, C, D
    ``outputs/figures/fig_{tag}.{png,pdf}``  mAP50 per test set; val mAP50-95 and box losses
                                             per epoch (does the variant overfit less?)

Usage:
    python -m src.eval.variants                 # every tag in configs/experiments.yaml
    python -m src.eval.variants --tags aug
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval import aggregate as agg
from src.eval.evaluate import results_file
from src.utils.common import base_parser, load_config, project_path, setup_logging

log = logging.getLogger("variants")
A_METRICS = {
    "mAP50": "mAP50",
    "mAP50_95": "mAP50-95",
    "P": "precision",
    "R": "recall",
    "F1": "F1",
    "AP_small": "AP_small",
    "AP_medium": "AP_medium",
    "AP_large": "AP_large",
}


def experiment_tags() -> dict[str, str]:
    """Tags of ``configs/experiments.yaml``.

    Returns:
        ``{tag: experiment id}``.
    """
    exps = load_config("experiments")["experiments"]
    return {spec["tag"]: e for e, spec in exps.items() if spec.get("tag")}


def compare(base: pd.DataFrame, var: pd.DataFrame) -> pd.DataFrame:
    """Per-metric comparison of a variant with its base configuration.

    Args:
        base: FP32 rows of the base configuration (``results.csv``).
        var: FP32 rows of the variant (``results_{tag}.csv``).

    Returns:
        Display table indexed by ``metric (test set)``.
    """
    jobs = [(m, name, "A") for m, name in A_METRICS.items()]
    jobs += [("mAP50", "mAP50", s) for s in agg.SETS if s != "A"]
    rows: dict[str, dict[str, Any]] = {}
    for m, name, s in jobs:
        b = base[base["testset"] == s].set_index("seed")[m]
        v = var[var["testset"] == s].set_index("seed")[m]
        if v.empty or b.empty:
            continue
        paired = (v - b).dropna()  # only seeds trained in both
        sb, sv = (x.std() if len(x) > 1 else 0.0 for x in (b, v))
        diff = v.mean() - b.mean()
        if len(b) < 2 or len(v) < 2:
            verdict = "n<2"
        else:
            verdict = "n.s." if abs(diff) < sb + sv else ("better" if diff > 0 else "worse")
        rows[f"{name} ({s})"] = {
            "base": agg.pm(b.mean(), sb, len(b)),
            "variant": agg.pm(v.mean(), sv, len(v)),
            "Δ paired": agg.pm(
                paired.mean(), paired.std() if len(paired) > 1 else 0.0, len(paired)
            ),
            "Δ per seed": ", ".join(f"s{k} {d:+.3f}" for k, d in paired.items()),
            "verdict": verdict,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def fig_variant(
    base: pd.DataFrame,
    var: pd.DataFrame,
    curves: pd.DataFrame,
    names: tuple[str, str],
    out: Path | None = None,
) -> plt.Figure:
    """Variant vs base: mAP50 per test set, val mAP50-95 per epoch, train vs val box loss.

    Args:
        base: FP32 rows of the base configuration.
        var: FP32 rows of the variant.
        curves: :func:`aggregate.load_curves` rows of both configurations (may be empty).
        names: ``(base config, variant config)``.
        out: Save path stem, or ``None``.

    Returns:
        Figure.
    """
    colors = dict(zip(names, ["tab:blue", "tab:red"], strict=True))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    ax = axes[0]
    sets = [s for s in agg.SETS if s in set(var["testset"])]
    x, w = np.arange(len(sets)), 0.38
    stats = []
    for k, (n, d) in enumerate(zip(names, (base, var), strict=True)):
        g = d[d["testset"].isin(sets)].groupby("testset")["mAP50"].agg(["mean", "std"])
        g = g.reindex(sets).fillna(0.0)
        ax.bar(x + (k - 0.5) * w, g["mean"], w, yerr=g["std"], capsize=2, color=colors[n], label=n)
        stats.append(g)
    for i, s in enumerate(sets):
        d = stats[1].loc[s, "mean"] - stats[0].loc[s, "mean"]
        top = max(g.loc[s, "mean"] + g.loc[s, "std"] for g in stats)
        ax.text(i, top + 0.01, f"{d:+.3f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(sets)
    ax.set_ylabel("mAP50 (seed mean ± std)")
    ax.set_title("mAP50 per test set (variant - base above each pair)", fontsize=9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    m = "metrics/mAP50-95(B)"
    if curves.empty:
        for ax in axes[1:]:
            ax.text(0.5, 0.5, "no results.csv of these runs", ha="center", transform=ax.transAxes)
    else:
        ax = axes[1]
        for n in names:
            for k, (seed, g) in enumerate(curves[curves["config"] == n].groupby("seed")):
                ls = ["-", "--", ":"][k % 3]
                ax.plot(g["epoch"], g[m], color=colors[n], ls=ls, lw=1, label=f"{n} s{seed}")
        ax.set_title("Validation mAP50-95 per epoch", fontsize=9)
        ax.set_ylabel("val mAP50-95")
        ax.legend(fontsize=6)
        ax = axes[2]
        seed = curves["seed"].min()
        for n in names:
            g = curves[(curves["config"] == n) & (curves["seed"] == seed)]
            ax.plot(g["epoch"], g["train/box_loss"], color=colors[n], lw=1, label=f"{n} train")
            ax.plot(g["epoch"], g["val/box_loss"], color=colors[n], ls="--", lw=1, label=f"{n} val")
        ax.set_title(
            f"Box loss, seed {seed} (stronger augmentation: higher train loss, smaller gap?)",
            fontsize=9,
        )
        ax.set_ylabel("box loss")
        ax.legend(fontsize=6)
    for ax in axes[1:]:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.suptitle(f"{names[1]} vs {names[0]} (same network and cost, training change only)")
    fig.tight_layout()
    agg.save_fig(fig, out)
    return fig


def main() -> None:
    """CLI entry point."""
    parser = base_parser(__doc__ or "")
    parser.add_argument("--tags", nargs="+", help="Only these tags (default: all)")
    args = parser.parse_args()
    setup_logging("variants")
    ecfg = load_config("eval")
    sfx = "_quick" if args.quick else ""
    res, _ = agg.load(args.quick)
    runs = project_path(load_config("data")["paths"]["runs"])
    for tag, exp in experiment_tags().items():
        if args.tags and tag not in args.tags:
            continue
        f = results_file(ecfg, tag, args.quick)
        if not f.exists():
            log.warning("[%s] %s missing: train %s, then run src.eval.evaluate", tag, f.name, exp)
            continue
        var = pd.read_csv(f)
        var = var[var["precision"] == "fp32"]
        for vc, v in var.groupby("config"):
            bc = str(vc).removesuffix(f"_{tag}")
            b = res[(res["config"] == bc) & (res["precision"] == "fp32")]
            if b.empty:
                log.warning("[%s] no results of the base configuration %s - skipped", vc, bc)
                continue
            table = compare(b, v)
            log.info("%s (%s) vs %s:\n%s", vc, exp, bc, table.to_string())
            if args.dry_run:
                continue
            curves = pd.DataFrame()
            if not args.quick:  # quick runs are pipeline checks only (as in aggregate.py)
                curves = pd.concat([agg.load_curves(runs), agg.load_curves(runs, tag)])
            if not curves.empty:
                curves = curves[curves["config"].isin([bc, vc])]
            stem = f"{tag}{sfx}" if var["config"].nunique() == 1 else f"{tag}_{bc}{sfx}"
            agg.save(table, f"tab_{stem}", project_path(ecfg["paths"]["tables"]))
            fig_variant(
                b, v, curves, (bc, str(vc)), project_path(ecfg["paths"]["figures"]) / f"fig_{stem}"
            )
            plt.close("all")


if __name__ == "__main__":
    main()
