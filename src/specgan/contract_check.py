"""Check that synthetic cycles satisfy the downstream input contract (no augmentation or
feature module of another member is implemented here).

    python -m src.specgan.contract_check --synthetic-dir <out_root>/icbhi/cycle/<run>_s<step>_seed<seed>

Contract (Member 1 output, consumed by Members 3-5): one .npy per cycle, 1-D float32 of
128000 samples at 16 kHz, finite, peak-normalised to 1, with a manifest row carrying all real
manifest columns plus provenance. Library-level smoke calls only: the waveform must be
accepted by STFT/time-stretch primitives (used by time/VTLP augmentation) and produce
Mel/MFCC/CQT features with the same shapes and dtypes as a real cycle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..gan.synthetic import (CORE_COLUMNS, REAL_COLUMNS, label_ids_consistent,
                             validate_synthetic_manifest)
from ..gan.utils import project_path, write_json


def _features(x: np.ndarray, sr: int) -> dict:
    import librosa
    return {"stft": np.abs(librosa.stft(x, n_fft=512, hop_length=128)),
            "mel": librosa.feature.melspectrogram(y=x, sr=sr, n_fft=1024, hop_length=256, n_mels=64),
            "mfcc": librosa.feature.mfcc(y=x, sr=sr, n_mfcc=20),
            "cqt": np.abs(librosa.cqt(x, sr=sr, hop_length=512, fmin=32.7, n_bins=84)),
            "time_stretch": librosa.effects.time_stretch(x, rate=1.1)}


def check(syn_dir: Path, real_example: np.ndarray, classes: list[str], sr: int = 16000,
          length: int = 128000) -> dict:
    df = pd.read_csv(syn_dir / "manifest_train_synthetic.csv")
    validate_synthetic_manifest(df)
    # ICBHI: every real ICBHI column; other datasets: Member 1's dataset-independent columns
    required = REAL_COLUMNS if set(df["dataset"]) <= {"icbhi"} else CORE_COLUMNS
    res = {"n_rows": len(df), "manifest_has_all_real_columns": set(required) <= set(df.columns),
           "label_ids_consistent": label_ids_consistent(df, classes),
           "patient_id_all_null": bool(df["patient_id"].isna().all()),
           "split_values": sorted(set(df["split"])), "sample_id_unique": bool(df["sample_id"].is_unique)}
    bad = []
    ref = {k: (v.shape, v.dtype, bool(np.isfinite(v).all())) for k, v in _features(real_example, sr).items()}
    feat_ok = True
    for p in df["npy_path"]:
        x = np.load(syn_dir / p)
        if x.ndim != 1 or x.shape[0] != length or x.dtype != np.float32 or not np.isfinite(x).all() \
                or abs(float(np.abs(x).max()) - 1.0) > 1e-5:
            bad.append(p)
        f = _features(x, sr)
        feat_ok &= all(f[k].shape == ref[k][0] and f[k].dtype == ref[k][1] and np.isfinite(f[k]).all()
                       for k in f)
    res |= {"waveform_format_violations": len(bad), "sr_assumed": sr, "length": length,
            "features_same_shape_dtype_as_real_and_finite": bool(feat_ok),
            "feature_shapes": {k: list(v[0]) for k, v in ref.items()},
            "all_ok": not bad and feat_ok and res["manifest_has_all_real_columns"]
            and res["label_ids_consistent"] and res["patient_id_all_null"]}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    from .train import load_config
    from ..gan.splits import load_split
    cfg = load_config(a.config, [*a.set, "data.protocol=strict"])
    gan_train, _, _ = load_split(cfg)
    real = np.load(project_path(cfg["data"]["processed_root"]) / gan_train["npy_path"].iloc[0])
    syn_dir = Path(a.synthetic_dir)
    res = check(syn_dir, real.astype(np.float32), list(cfg["data"]["classes"]))
    write_json(syn_dir / "contract_check.json", res)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
