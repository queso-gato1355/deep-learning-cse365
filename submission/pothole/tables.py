"""Result tables and the efficiency ranking (ported from the project's
``src/eval/aggregate.py`` and ``src/eval/ensemble.py``).

Everything is derived from the per-run results dataframe (re-scored from cache by
``rescore.py``) and the bundled ``speed.csv``.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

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


def order_key(configs: pd.Index) -> pd.Index:
    """Sort key placing configurations in efficiency-ladder order (unknown ones last)."""
    return pd.Index([ORDER.index(c) if c in ORDER else len(ORDER) for c in configs])


def seed_stats(res: pd.DataFrame, metric: str, testset: str, precision: str = "fp32") -> pd.DataFrame:
    """Mean, std and seed count of ``metric`` per configuration on one test set."""
    d = res[(res["testset"] == testset) & (res["precision"] == precision)]
    g = d.groupby("config")[metric].agg(["mean", "std", "count"]).rename(columns={"count": "n"})
    g["std"] = g["std"].fillna(0.0)
    return g.sort_index(key=order_key)


def ns_mark(stats: pd.DataFrame, anchor: str) -> pd.Series:
    """Apply the "difference < sum of stds" rule against the anchor configuration."""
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
    """Format ``mean +- std`` (or just the mean for a single seed)."""
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if n > 1 else f"{mean:.{digits}f}"


COST_COLS = {"GFLOPs_eff": "GFLOPs", "CPU FP32 ms": "CPU"}


def cost_change(cost: dict[str, float], ref: dict[str, float]) -> str:
    """Relative cost of a configuration against a reference, e.g. ``"-44% GFLOPs, -27% CPU"``."""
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


def verdict(mean, std, n, ref_mean, ref_std, ref_n, cost: str = "") -> str:
    """Seed-noise verdict that reports a gain as such and pairs anything else with its cost."""
    diff = mean - ref_mean
    if n < 2 or ref_n < 2:
        head = f"n<2 ({diff:+.3f})"
    elif diff > std + ref_std:
        return f"better ({diff:+.3f})"
    else:
        head = f"{'n.s.' if abs(diff) < std + ref_std else 'worse'} ({diff:+.3f})"
    return f"{head}; {cost}" if cost else head


def efficiency_table(res: pd.DataFrame, spd: pd.DataFrame) -> pd.DataFrame:
    """Cost (params, effective GFLOPs, latency) next to accuracy, incl. the FP16 change."""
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


def accuracy_table(res: pd.DataFrame, anchor: str, eff: pd.DataFrame | None = None) -> pd.DataFrame:
    """Test set A accuracy per configuration (mean +- std over seeds) with verdicts."""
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
                marks[c] = verdict(r["mean"], r["std"], int(r["n"]),
                                   a["mean"], a["std"], int(a["n"]), cost_change(cost, ref))
            out["vs anchor (mAP50)"] = pd.Series(marks)
        if m == "mAP50_95":
            out["seeds"] = s["n"].astype(int)
            out["vs anchor (mAP50-95)"] = ns_mark(s, anchor)
    return out


def robustness_table(res: pd.DataFrame) -> pd.DataFrame:
    """Mean mAP50 on every test set plus relative drops (domain shift / rain)."""
    d = res[res["precision"] == "fp32"]
    per_run = d.pivot_table(index=["config", "run_id"], columns="testset", values="mAP50")
    for x in ["B1", "B2", "B3", "C"]:
        if x in per_run and "A" in per_run:
            per_run[f"drop_{x}"] = (per_run["A"] - per_run[x]) / per_run["A"]
    if "C" in per_run and "D" in per_run:
        per_run["drop_C->D"] = (per_run["C"] - per_run["D"]) / per_run["C"]
    t = per_run.groupby("config").mean()
    cols = [c for c in SETS if c in t] + [c for c in t if c.startswith("drop")]
    return t[cols].sort_index(key=order_key)


# --- Ensembles -------------------------------------------------------------

def config_of(run_id: str) -> str:
    """Strip the seed suffix (``yolo26n_rdd_640_s42`` -> ``yolo26n_rdd_640``)."""
    return re.sub(r"_s\d+$", "", run_id)


def replicates(spec: dict) -> list[list[str]]:
    """Expand an ensemble entry of ``eval.yaml`` into replicates (lists of member run ids)."""
    if "runs" in spec:
        return [list(r) for r in spec["runs"]]
    return [[f"{c}_s{s}" for c in spec["configs"]] for s in spec["seeds"]]


def ensemble_table(ens: pd.DataFrame, res: pd.DataFrame, spd: pd.DataFrame, ecfg: dict) -> pd.DataFrame:
    """Seed mean +- std of every ensemble next to the single-model baselines, with summed cost."""
    single = res[res["precision"] == "fp32"]
    single = single[single["config"].isin(ecfg["ensemble"]["baselines"])]
    single = single.assign(name=single["config"], members=single["config"], fusion="—")
    ens = ens.assign(name=ens["ensemble"] + " (" + ens["fusion"] + ")")
    both = pd.concat([single, ens], ignore_index=True)
    eff = efficiency_table(res, spd)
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
        r: dict = {"members": " + ".join(configs), "fusion": d["fusion"].iloc[0]}
        r["replicates"] = int(a.loc[n, "count"])
        for col, label in [("mAP50", "mAP50"), ("mAP50_95", "mAP50-95"), ("P", "precision"),
                           ("R", "recall"), ("F1", "F1"), ("AP_small", "AP_small")]:
            g = d[d["testset"] == "A"][col]
            r[f"{label} (A)"] = pm(g.mean(), g.std() if len(g) > 1 else 0.0, len(g))
        for b in ecfg["ensemble"]["baselines"]:
            if n == b or b not in a.index:
                r[f"vs {b} (mAP50)"] = "—"
                continue
            x, y = a50.loc[n], a50.loc[b]
            r[f"vs {b} (mAP50)"] = verdict(x["mean"], x["std"], int(x["count"]),
                                           y["mean"], y["std"], int(y["count"]),
                                           cost_change(cost_of(configs), cost_of([b])))
        for s in ["B1", "C", "D"]:
            g = d[d["testset"] == s]["mAP50"]
            r[f"mAP50 ({s})"] = round(g.mean(), 3) if len(g) else np.nan
        for c in cost_cols:
            r[c] = round(sum(eff.loc[k, c] for k in configs if k in eff.index), 3)
        rows[n] = r
    return pd.DataFrame.from_dict(rows, orient="index")


# --- Pothole Efficiency Score (PES) ---------------------------------------

PES_WEIGHTS = {"accuracy": 0.50, "gflops": 0.25, "cpu": 0.25}


def _minmax(s: pd.Series, invert: bool = False) -> pd.Series:
    lo, hi = s.min(), s.max()
    n = (s - lo) / (hi - lo) if hi > lo else pd.Series(1.0, index=s.index)
    return 1 - n if invert else n


# Ensembles included in the ranking: the two efficiency-first nano resolution
# ensembles (same set the report/slides rank). Average fusion only.
PES_ENSEMBLES = ("yolo26n_640+480", "yolo26n_480+320")


def pes_ranking(res: pd.DataFrame, spd: pd.DataFrame, ens: pd.DataFrame, ecfg: dict,
                include_ensembles: tuple[str, ...] = PES_ENSEMBLES) -> pd.DataFrame:
    """One efficiency-first score per candidate: 0.50*accuracy + 0.25*GFLOPs + 0.25*CPU.

    Accuracy = mAP50 on test set A (higher is better); the two cost axes
    (effective GFLOPs and CPU latency) are inverted so cheaper is better. Every
    axis is min-max normalised to [0, 1] across all candidates, so the score is
    relative. Single models and the nano resolution ensembles (average fusion) are
    ranked together, matching the report.
    """
    eff = efficiency_table(res, spd)
    acc50 = seed_stats(res, "mAP50", "A")["mean"]
    rows = {}
    for c in eff.index:
        rows[c] = {
            "kind": "single",
            "mAP50 (A)": float(acc50.get(c, np.nan)),
            "GFLOPs": float(eff.loc[c, "GFLOPs_eff"]) if "GFLOPs_eff" in eff else np.nan,
            "CPU ms": float(eff.loc[c, "CPU FP32 ms"]) if "CPU FP32 ms" in eff else np.nan,
        }
    # add the average-fusion ensembles
    et = ensemble_table(ens, res, spd, ecfg)
    for name, r in et.iterrows():
        if r["fusion"] != "avg" or name.rsplit(" (", 1)[0] not in include_ensembles:
            continue
        rows[name] = {
            "kind": "ensemble",
            "mAP50 (A)": float(str(r["mAP50 (A)"]).split(" ")[0]),
            "GFLOPs": float(r.get("GFLOPs_eff", np.nan)),
            "CPU ms": float(r.get("CPU FP32 ms", np.nan)),
        }
    t = pd.DataFrame.from_dict(rows, orient="index").dropna(subset=["mAP50 (A)", "GFLOPs", "CPU ms"])
    acc_n = _minmax(t["mAP50 (A)"])
    gfl_n = _minmax(t["GFLOPs"], invert=True)
    cpu_n = _minmax(t["CPU ms"], invert=True)
    t["PES"] = (PES_WEIGHTS["accuracy"] * acc_n + PES_WEIGHTS["gflops"] * gfl_n
                + PES_WEIGHTS["cpu"] * cpu_n)
    t = t.sort_values("PES", ascending=False)
    t.insert(0, "rank", range(1, len(t) + 1))
    for col in ("mAP50 (A)", "GFLOPs", "CPU ms", "PES"):
        t[col] = t[col].round(3)
    return t
