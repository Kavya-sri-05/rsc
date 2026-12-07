"""Core waveform operations: load/resample, slice, fix length, normalise."""
from __future__ import annotations

import math
from pathlib import Path

import librosa
import numpy as np


def load_audio(path: str | Path, target_sr: int) -> np.ndarray:
    """Load as mono float32 and resample to ``target_sr``."""
    y, _ = librosa.load(str(path), sr=target_sr, mono=True)
    return np.ascontiguousarray(y, dtype=np.float32)


def slice_audio(y: np.ndarray, sr: int, start_s: float, end_s: float) -> np.ndarray:
    """Cut [start_s, end_s) out of a waveform (clamped to the signal length)."""
    a = max(int(round(start_s * sr)), 0)
    b = min(int(round(end_s * sr)), len(y))
    return y[a:b] if b > a else y[:0]


def fix_length(
    y: np.ndarray,
    target_len: int,
    pad_mode: str = "circular",
    truncate_mode: str = "start",
) -> tuple[np.ndarray, bool, bool]:
    """Force ``y`` to exactly ``target_len`` samples.

    Shorter -> circular padding (repeat the signal) or zero padding.
    Longer  -> truncate from the start (or the centre).
    Returns (waveform, was_padded, was_truncated).
    """
    n = len(y)
    if n == target_len:
        return y, False, False

    if n > target_len:
        s = (n - target_len) // 2 if truncate_mode == "center" else 0
        return y[s:s + target_len], False, True

    if n == 0:
        return np.zeros(target_len, dtype=np.float32), True, False

    if pad_mode == "circular":
        out = np.tile(y, math.ceil(target_len / n))[:target_len]
    elif pad_mode == "zero":
        out = np.pad(y, (0, target_len - n))
    else:
        raise ValueError(f"Unknown pad_mode: {pad_mode}")
    return out, True, False


def normalize_amplitude(
    y: np.ndarray, method: str = "peak", eps: float = 1e-8
) -> tuple[np.ndarray, bool]:
    """Amplitude normalisation. Returns (waveform, is_silent).

    peak   : y / max|y|  -> values in [-1, 1]
    zscore : (y - mean) / std
    none   : unchanged
    """
    if method == "none":
        return y, False
    if method == "peak":
        scale = float(np.max(np.abs(y)))
        if scale < eps:
            return np.zeros_like(y), True
        return (y / scale).astype(np.float32), False
    if method == "zscore":
        std = float(np.std(y))
        if std < eps:
            return np.zeros_like(y), True
        return ((y - float(np.mean(y))) / std).astype(np.float32), False
    raise ValueError(f"Unknown normalize method: {method}")


def process_segment(y_seg: np.ndarray, audio_cfg: dict) -> tuple[np.ndarray, dict]:
    """Length fixing followed by amplitude normalisation (order as in the architecture)."""
    sr = audio_cfg["target_sr"]
    target_len = int(round(audio_cfg["duration_sec"] * sr))
    x, padded, truncated = fix_length(
        y_seg, target_len, audio_cfg["pad_mode"], audio_cfg["truncate_mode"]
    )
    x, silent = normalize_amplitude(x, audio_cfg["normalize"])
    return x.astype(audio_cfg.get("dtype", "float32")), {
        "padded": padded, "truncated": truncated, "silent": silent,
    }
