"""Filesystem locations (project folder when run from source)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def runs_dir() -> Path:
    return PROJECT_ROOT / "runs"


def champions_dir() -> Path:
    return PROJECT_ROOT / "champions"


def presets_dir() -> Path:
    return PROJECT_ROOT / "presets"


def results_dir() -> Path:
    return PROJECT_ROOT / "results"


def experiments_dir() -> Path:
    return PROJECT_ROOT / "experiments_out"


def settings_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    d = Path(base) / "GA Rocket Lab"
    d.mkdir(parents=True, exist_ok=True)
    return d
