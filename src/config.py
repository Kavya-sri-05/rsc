"""Configuration loading and path helpers."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "preprocess.yaml"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    """Resolve a path relative to the project root (absolute paths pass through)."""
    return PROJECT_ROOT / Path(p)


def get_paths(cfg: dict) -> dict[str, Path]:
    return {
        "icbhi": resolve(cfg["paths"]["icbhi_dir"]),
        "sprsound": resolve(cfg["paths"]["sprsound_dir"]),
        "processed": resolve(cfg["paths"]["processed_dir"]),
    }
