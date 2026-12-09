"""Small shared helpers for the GAN module."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

from ..config import PROJECT_ROOT, resolve

DEFAULT_GAN_CONFIG = PROJECT_ROOT / "configs" / "gan_icbhi.yaml"


def load_gan_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """Load the GAN YAML config and apply ``section.key=value`` overrides (YAML-parsed)."""
    path = Path(path) if path else DEFAULT_GAN_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        if not _:
            raise ValueError(f"Override must look like section.key=value, got: {ov}")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def project_path(p: str | Path) -> Path:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    return resolve(p)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is a GAN dependency
        pass


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def deep_copy(cfg: dict) -> dict:
    return copy.deepcopy(cfg)


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, tuple)):
        return sorted(o)
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def available_commit_gb() -> float | None:
    """Free system commit (RAM + page file) in GB on Windows; None elsewhere.

    On this machine a CUDA PyTorch process commits ~2.2 GB before doing any work, and the
    page file cannot grow (system drive nearly full), so low commit causes allocation failures.
    """
    if os.name != "nt":
        return None
    import ctypes

    class MEMSTAT(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMSTAT(); st.dwLength = ctypes.sizeof(MEMSTAT)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPageFile / 2**30


def keep_system_awake(enable: bool = True) -> bool:
    """Ask Windows not to enter sleep / Modern Standby while this process runs (released
    automatically when the process exits). Does not change system power settings.
    Returns True if the request was accepted. Two standby periods stalled an earlier run."""
    if os.name != "nt":
        return False
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if enable else 0)
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
