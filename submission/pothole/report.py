"""Clean, human-facing console output and a written run summary."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

WIDTH = 92


def rule(char: str = "=") -> str:
    return char * WIDTH


def header(title: str) -> str:
    """A boxed section banner."""
    return f"\n{rule()}\n  {title}\n{rule()}"


def frame(df: pd.DataFrame, floatfmt: str = "%.3f", max_rows: int | None = None) -> str:
    """Render a dataframe as a monospaced table for the console."""
    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.max_colwidth", 40, "display.float_format",
                           lambda v: (floatfmt % v)):
        s = df.head(max_rows).to_string() if max_rows else df.to_string()
    return s


class Report:
    """Collects everything printed so it can also be written to ``SUMMARY.txt``."""

    def __init__(self) -> None:
        self._buf = io.StringIO()

    def say(self, text: str = "") -> None:
        print(text)
        self._buf.write(text + "\n")

    def section(self, title: str) -> None:
        self.say(header(title))

    def table(self, title: str, df: pd.DataFrame, **kw) -> None:
        self.say(f"\n[{title}]")
        self.say(frame(df, **kw))

    def save(self, path: Path) -> None:
        path.write_text(self._buf.getvalue(), encoding="utf-8")
