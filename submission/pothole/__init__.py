"""Lightweight pothole detection — reproducible evaluation package.

One command (`python run.py`) re-scores every experiment from the cached model
predictions, rebuilds the result tables, figures and the efficiency ranking, and
runs a live detection demo with the final model. No retraining, no dataset
download, CPU is enough. See README.md / README.ko.md.
"""

__all__ = ["paths", "scoring", "tables", "rescore", "figures", "demo", "report", "pipeline"]
