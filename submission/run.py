#!/usr/bin/env python3
"""Single entry point for the submission.

    python run.py            # create .venv, install deps, reproduce everything + demo
    python run.py --no-demo  # skip the live inference demo (tables + figures only)
    python run.py --no-venv  # run in the current interpreter (deps already installed)

The first run creates an isolated virtual environment in ``.venv`` and installs
the pinned requirements, then re-executes itself inside it. Nothing is installed
into the system Python. CPU is enough; a CUDA GPU is used automatically if present.
"""

from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQ = ROOT / "requirements.txt"


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_venv() -> Path:
    if not VENV.exists():
        print("[setup] creating virtual environment in .venv ...", flush=True)
        venv.EnvBuilder(with_pip=True).create(VENV)
    py = venv_python()
    print("[setup] installing requirements (first run downloads PyTorch; may take a few minutes) ...", flush=True)
    base = [str(py), "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    subprocess.check_call(base + ["--upgrade", "pip"])
    subprocess.check_call(base + ["-r", str(REQ)])
    return py


def main() -> None:
    argv = sys.argv[1:]
    if os.environ.get("POTHOLE_IN_VENV") == "1" or "--no-venv" in argv:
        sys.path.insert(0, str(ROOT))
        from pothole.pipeline import run_all

        run_all([a for a in argv if a != "--no-venv"])
        return
    py = ensure_venv()
    env = dict(os.environ, POTHOLE_IN_VENV="1")
    raise SystemExit(subprocess.call([str(py), str(ROOT / "run.py"), *argv], env=env))


if __name__ == "__main__":
    main()
