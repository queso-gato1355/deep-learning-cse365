#!/usr/bin/env bash
# One-command reproduction (macOS / Linux). Requires Python 3.10+.
set -e
cd "$(dirname "$0")"
exec python3 run.py "$@"
