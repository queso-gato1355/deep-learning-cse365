"""Orchestrates the whole reproduction: one call runs every step and writes the
clean deliverables under ``report_out/``.

Steps
  1. Re-score every experiment from the cached predictions  -> results.csv, ensemble.csv
  2. Build the result tables (accuracy, efficiency, robustness, ensembles)
  3. Rank every candidate with the Pothole Efficiency Score (PES)
  4. Render the accuracy-vs-cost and robustness figures
  5. Run the live detection demo with the final model, copy the demo video
  6. Write SUMMARY.txt
"""

from __future__ import annotations

import time

from . import figures, paths, rescore, tables
from .report import Report


def run_all(args: list[str] | None = None) -> None:
    args = args or []
    skip_demo = "--no-demo" in args
    t0 = time.time()
    paths.ensure_dirs()
    ecfg = paths.eval_config()
    anchor = ecfg["anchor"]
    rep = Report()

    rep.say(report_title())
    rep.section("STEP 1/5 · Re-scoring every experiment from cached predictions")
    res = rescore.build_results()
    ens = rescore.build_ensembles()
    rep.say(f"  Scored {res['config'].nunique()} configurations x {res['testset'].nunique()} test sets "
            f"({len(res)} rows) and {ens['ensemble'].nunique() if len(ens) else 0} ensembles — no GPU, no dataset.")

    rep.section("STEP 2/5 · Result tables")
    eff = tables.efficiency_table(res, _speed())
    acc = tables.accuracy_table(res, anchor, eff)
    rob = tables.robustness_table(res)
    ens_tab = tables.ensemble_table(ens, res, _speed(), ecfg) if len(ens) else None
    rep.table("Accuracy on test set A (seed mean +/- std, verdict vs the anchor)", acc)
    rep.table("Efficiency (cost next to accuracy)", eff, floatfmt="%.3f")
    rep.table("Robustness (mAP50 per domain, relative drops)", rob)
    if ens_tab is not None:
        show = ens_tab[[c for c in ens_tab.columns if c.startswith(("members", "fusion", "mAP50", "vs ", "GFLOPs", "CPU"))]]
        rep.table("Cost-matched ensembles vs single baselines", show)

    rep.section("STEP 3/5 · Efficiency ranking (Pothole Efficiency Score)")
    pes = tables.pes_ranking(res, _speed(), ens, ecfg)
    rep.say("  PES = 0.50*accuracy(mAP50 on A) + 0.25*GFLOPs + 0.25*CPU, each min-max normalised, cost inverted.")
    rep.table("Ranking (1 = best efficiency-accuracy trade-off)", pes)
    if len(pes):
        best = pes.index[0]
        rep.say(f"\n  => Final pick: {best}  (PES {pes.iloc[0]['PES']:.3f})")

    rep.section("STEP 4/5 · Figures")
    for p in figures.build_all(res, _speed(), paths.REPORT_FIGURES):
        rep.say(f"  wrote {p.relative_to(paths.ROOT)}")

    rep.section("STEP 5/5 · Live detection demo (final model)")
    if skip_demo:
        rep.say("  skipped (--no-demo)")
    else:
        try:
            info = demo_run()
            if info.get("ok"):
                rep.say(f"  device: {info['device']}  |  ensemble threshold: {info['threshold']}  |  "
                        f"{info['total_detections']} detections over {info['n_images']} frames")
                rep.say(f"  wrote {info['grid'].relative_to(paths.ROOT)}")
                if info.get("video"):
                    rep.say(f"  wrote {info['video'].relative_to(paths.ROOT)}")
            else:
                rep.say(f"  demo skipped: {info.get('reason')}")
        except Exception as e:  # keep the pipeline resilient on a CPU-only box
            rep.say(f"  demo could not run ({type(e).__name__}: {e}); results above are unaffected.")

    # persist clean copies of the tables
    for name, df in [("accuracy_A", acc), ("efficiency", eff), ("robustness", rob), ("pes_ranking", pes)]:
        df.to_csv(paths.REPORT_TABLES / f"{name}.csv")
    if ens_tab is not None:
        ens_tab.to_csv(paths.REPORT_TABLES / "ensembles.csv")

    rep.section(f"DONE in {time.time() - t0:.1f}s — deliverables in  report_out/")
    rep.say("  report_out/tables/   result tables (csv)")
    rep.say("  report_out/figures/  accuracy-vs-cost, robustness, demo detection grid")
    rep.say("  report_out/demo/     per-frame detections + combined dashcam video")
    rep.save(paths.REPORT / "SUMMARY.txt")
    rep.say(f"\n  Full log saved to  report_out/SUMMARY.txt")


def demo_run() -> dict:
    from . import demo

    return demo.run_demo()


def _speed():
    import pandas as pd

    f = paths.RESULTS / "speed.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def report_title() -> str:
    return (
        "\n" + "#" * 92 + "\n"
        "#  Lightweight Pothole Detection — reproducing every experiment from cached predictions\n"
        "#  UNIST CSE36501 · one command, no retraining, CPU is enough\n"
        + "#" * 92
    )
