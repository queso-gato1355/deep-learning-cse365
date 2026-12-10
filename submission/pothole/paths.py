"""Project paths and config loading for the submission package.

The package root is the folder that holds ``run.py``. Everything the pipeline
reads or writes lives under it, so the package is fully self-contained and can be
copied anywhere.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT: Path = Path(__file__).resolve().parents[1]

CONFIG: Path = ROOT / "configs"
ASSETS: Path = ROOT / "assets"
SAMPLES: Path = ASSETS / "samples"
DEMO_SRC: Path = ASSETS / "demo"

OUTPUTS: Path = ROOT / "outputs"
PREDS: Path = OUTPUTS / "eval" / "preds"
RUNS: Path = OUTPUTS / "runs"
RESULTS: Path = OUTPUTS / "results"
TABLES: Path = OUTPUTS / "tables"
FIGURES: Path = OUTPUTS / "figures"
LOGS: Path = OUTPUTS / "logs"

# Where the pipeline writes the clean, human-facing deliverables.
REPORT: Path = ROOT / "report_out"
REPORT_TABLES: Path = REPORT / "tables"
REPORT_FIGURES: Path = REPORT / "figures"
REPORT_DEMO: Path = REPORT / "demo"


@lru_cache(maxsize=1)
def eval_config() -> dict[str, Any]:
    """Parsed ``configs/eval.yaml`` (test sets, ensembles, anchor, paths)."""
    return yaml.safe_load((CONFIG / "eval.yaml").read_text(encoding="utf-8"))


def ensure_dirs() -> None:
    """Create every output folder the pipeline writes to."""
    for d in (RESULTS, TABLES, FIGURES, LOGS, REPORT, REPORT_TABLES, REPORT_FIGURES, REPORT_DEMO):
        d.mkdir(parents=True, exist_ok=True)


def weights_path(run_id: str) -> Path:
    """Path to a run's trained weights (``best.pt``)."""
    return RUNS / run_id / "weights" / "best.pt"
