"""Re-score every experiment from the cached predictions.

Rebuilds ``results.csv`` (single runs) and ``ensemble.csv`` (the cost-matched
ensembles) by loading each run's cached ``.npz`` and scoring it exactly as the
trained-model evaluation did. No GPU, no dataset, no retraining.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import paths, scoring


def build_results() -> pd.DataFrame:
    """Score every run x test set from cache and write ``outputs/results/results.csv``."""
    ecfg = paths.eval_config()
    sets = list(ecfg["testsets"])
    fp16_sets = ecfg["fp16_testsets"]
    rows = []
    for meta_f in sorted(paths.RUNS.glob("*/run_meta.json")):
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        rid = meta["run_id"]
        cache = paths.PREDS / rid
        val_f = cache / "val.npz"
        if not val_f.exists():
            continue
        thr = scoring.conf_threshold(dict(np.load(val_f)))
        base = {k: meta.get(k) for k in
                ("run_id", "exp", "model", "data_key", "imgsz", "seed", "teacher_run", "tag")}
        base |= {"config": rid.rsplit("_s", 1)[0], "params_M": meta.get("params_M"),
                 "gflops_train_input": meta.get("gflops"), "conf_thr": thr}
        jobs = [(s, "fp32") for s in sets] + [(s, "fp16") for s in fp16_sets if s in sets]
        for s, prec in jobs:
            name = s if prec == "fp32" else f"{s}_fp16"
            f = cache / f"{name}.npz"
            if not f.exists():
                continue
            p = dict(np.load(f))
            m = scoring.score(p, thr) | scoring.size_ap(p)
            rows.append(base | {"testset": s, "precision": prec} | m)
    res = pd.DataFrame(rows)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    res.to_csv(paths.RESULTS / "results.csv", index=False)
    return res


def _evaluate_ensemble(name: str, runs: list[str], sets: list[str], ecfg: dict) -> list[dict]:
    """Fuse and score one ensemble replicate on the val list (threshold) and each test set."""
    ens = ecfg["ensemble"]
    for r in runs:
        for s in ["val", *sets]:
            if not (paths.PREDS / r / f"{s}.npz").exists():
                return []  # a member is missing; skip this replicate
    rules = ens["fusions"]

    def fused(s: str) -> dict[str, dict[str, np.ndarray]]:
        parts = [dict(np.load(paths.PREDS / r / f"{s}.npz")) for r in runs]
        return scoring.fuse(parts, ens["iou"], ens["max_det"], rules)

    thr = {r: scoring.score(p, None)["conf_thr"] for r, p in fused("val").items()}
    seeds = "+".join(r.rsplit("_s", 1)[-1] for r in runs)
    base = {"ensemble": name, "members": " + ".join(runs), "seeds": seeds}
    out = []
    for s in sets:
        for rule, p in fused(s).items():
            m = scoring.score(p, thr[rule]) | scoring.size_ap(p)
            out.append(base | {"fusion": rule, "testset": s} | m)
    return out


def build_ensembles() -> pd.DataFrame:
    """Fuse and score every ensemble from cache and write ``outputs/results/ensemble.csv``."""
    ecfg = paths.eval_config()
    sets = list(ecfg["testsets"])
    rows = []
    for name, spec in ecfg["ensemble"]["sets"].items():
        for runs in replicates_of(spec):
            rows += _evaluate_ensemble(name, runs, sets, ecfg)
    ens = pd.DataFrame(rows)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    ens.to_csv(paths.RESULTS / "ensemble.csv", index=False)
    return ens


def replicates_of(spec: dict) -> list[list[str]]:
    """Member run ids per replicate (``runs`` list, or ``configs`` x ``seeds``)."""
    if "runs" in spec:
        return [list(r) for r in spec["runs"]]
    return [[f"{c}_s{s}" for c in spec["configs"]] for s in spec["seeds"]]
