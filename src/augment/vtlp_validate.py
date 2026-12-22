"""Validate VTLP output manifest, arrays, train-only rule and provenance.

Usage:
  python -m src.augment.vtlp_validate --manifest data/augmented/icbhi_vtlp/manifest_train_vtlp.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT


def validate(manifest: str, expected_sr: int = 16000, duration_sec: float = 8.0) -> dict:
    path = Path(manifest)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    df = pd.read_csv(path)
    required = {"npy_path", "split", "patient_id", "parent_sample_id",
                "augmented", "aug_ops", "aug_vtlp_alpha"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    if not df["split"].astype(str).str.lower().eq("train").all():
        raise ValueError("Non-training row found in VTLP manifest")
    if not df["aug_ops"].astype(str).eq("vtlp").all():
        raise ValueError("Unexpected augmentation operation in VTLP manifest")
    target_len = int(expected_sr * duration_sec)
    errors = []
    for rel in df["npy_path"]:
        audio_path = Path(str(rel))
        if not audio_path.is_absolute():
            audio_path = PROJECT_ROOT / audio_path
        if not audio_path.is_file():
            errors.append(f"missing: {audio_path}")
            continue
        x = np.load(audio_path, mmap_mode="r")
        if x.ndim != 1 or len(x) != target_len:
            errors.append(f"bad shape {x.shape}: {audio_path}")
            continue
        if not np.isfinite(x).all():
            errors.append(f"non-finite values: {audio_path}")
        if np.max(np.abs(x)) > 1.0 + 1e-5:
            errors.append(f"peak exceeds 1.0: {audio_path}")
    if errors:
        raise ValueError("VTLP validation failed:\\n" + "\\n".join(errors[:20]))
    result = {"rows": int(len(df)), "target_samples": target_len,
              "train_only": True, "all_files_valid": True}
    print(f"VTLP validation passed: {result}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--duration", type=float, default=8.0)
    args = ap.parse_args()
    validate(args.manifest, args.sr, args.duration)


if __name__ == "__main__":
    main()
