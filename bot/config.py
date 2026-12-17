"""Caricamento configurazione e percorsi del progetto."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "state"
DASH_DATA = ROOT / "docs" / "data"
KILL_SWITCH_FILE = ROOT / "KILL_SWITCH"


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
