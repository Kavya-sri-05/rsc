"""Real-data validation of Member 1's SPRSound output and the Member 2 SPRSound adaptation.

    python -m src.specgan.sprsound_validate [--out runs/sprsound_check/validation.json]

Aggregate results only (no file names or patient IDs). Requires Member 1's preprocessing:
``python -m src.preprocess --dataset sprsound``. Steps:

1. Manifests and arrays (all splits, format check only): 128000 samples, float32, finite, peak
   normalised; label vocabulary and derived labels consistent with src/labels.py.
2. Splits for all four tasks under both protocols (strict = patient-disjoint from every
   official test set; official = BioCAS 2022 train as released). No task is chosen here.
3. Representation compatibility on a few *training* clips per class (strict GAN-train split
   only): waveform -> 256x1000 GAN tensor -> Griffin-Lim waveform, and the STFT / Mel / MFCC /
   CQT / time-stretch features used downstream, compared with an ICBHI training cycle.
Test audio is format-checked in step 1 only; it is never used for anything else.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..gan.utils import project_path
from ..labels import (SPR_EVENT_CLASSES, SPR_RECORD_CLASSES, spr_event_binary,
                      spr_record_3class)
from .sprsound import TASKS

CFG = "configs/specgan_sprsound.yaml"


def check_manifests(root) -> dict:
    out = {}
    for level, classes in (("event", SPR_EVENT_CLASSES), ("record", SPR_RECORD_CLASSES)):
        for m in sorted((root / "sprsound" / level).glob("manifest_*.csv")):
            df = pd.read_csv(m, dtype={"patient_id": str})
            r = {"rows": len(df), "patients": int(df["patient_id"].nunique()),
                 "class_counts": df["label_name"].value_counts().reindex(classes, fill_value=0).to_dict(),
                 "label_name_in_member1_vocab": bool(df["label_name"].isin(classes).all()),
                 "label_id_matches_order": bool((df["label_id"] == df["label_name"].map(
                     {c: i for i, c in enumerate(classes)})).all()),
                 "padded": int(df["padded"].sum()), "truncated": int(df["truncated"].sum()),
                 "silent": int(df["silent"].sum()),
                 "orig_duration_sec_median": round(float(df["orig_duration_sec"].median()), 3)}
            if level == "event":
                r["label_binary_consistent"] = bool((df["label_binary"] == df["label_id"].map(spr_event_binary)).all())
            else:
                r["label_3class_consistent"] = bool((df["label_3class"] == df["label_id"].map(spr_record_3class)).all())
            if "subset" in df.columns:
                r["subset_counts"] = df["subset"].value_counts().to_dict()
            bad, peak_dev = 0, 0.0
            for p in df["npy_path"]:
                x = np.load(root / p, mmap_mode="r")
                ok = x.shape == (128000,) and x.dtype == np.float32 and np.isfinite(x).all()
                bad += not ok
                pk = float(np.abs(x).max())
                if pk > 0:
                    peak_dev = max(peak_dev, abs(pk - 1.0))
            r["array_format_violations"] = bad
            r["max_abs_peak_deviation_from_1"] = peak_dev
            out[f"{level}/{m.stem[len('manifest_'):]}"] = r
    return out


def check_splits() -> dict:
    from .protocols import build_splits
    from .train import load_config
    out = {}
    for task in TASKS:
        for protocol in ("strict", "official"):
            s = build_splits(load_config(project_path(CFG), [f"data.task={task}",
                                                                f"data.protocol={protocol}"]))
            out[f"task{task}/{protocol}"] = {k: s[k] for k in (
                "n_rows", "n_patients", "class_counts", "patients_per_class", "checks",
                "n_test_patients", "test_patient_sources", "search")} | {
                "val_optional_classes": s.get("val_optional_classes", [])}
    return out


def check_representation(n_per_class: int = 2, seed: int = 0) -> dict:
    import torch
    from ..gan.splits import load_split
    from .contract_check import _features
    from .models import spec_config
    from .spectral import gan_to_waveform, waveform_to_gan
    from .train import load_config
    icfg = load_config(None, ["data.protocol=strict"])
    itr, _, _ = load_split(icfg)
    ref = _features(np.load(project_path(icfg["data"]["processed_root"]) / itr["npy_path"].iloc[0]), 16000)
    ref = {k: (v.shape, v.dtype) for k, v in ref.items()}
    out = {}
    for task in ("1-2", "2-2"):                        # fine-grained classes cover 1-1 / 2-1 too
        cfg = load_config(project_path(CFG), [f"data.task={task}", "data.protocol=strict"])
        sc, gl = spec_config(cfg), int(cfg["spec"]["gl_iters"])
        tr, _, _ = load_split(cfg)
        rng = np.random.default_rng(seed)
        rows = []
        for c in cfg["data"]["classes"]:
            idx = np.flatnonzero(tr["label_name"].to_numpy() == c)
            rows += list(rng.choice(idx, min(n_per_class, len(idx)), replace=False))
        xs = np.stack([np.load(project_path(cfg["data"]["processed_root"]) / tr["npy_path"].iloc[i])
                       for i in rows]).astype(np.float32)
        t = waveform_to_gan(torch.from_numpy(xs), sc)
        hi = t[:, 0, 128:, :]                          # bins 128-255 = 4-8 kHz
        y = gan_to_waveform(t, sc, gl, seed=seed).numpy()
        feat_ok = True
        for w in (*xs, *y):
            f = _features(w.astype(np.float32), 16000)
            feat_ok &= all(f[k].shape == ref[k][0] and f[k].dtype == ref[k][1] and np.isfinite(f[k]).all()
                           for k in f)
        out[f"task{task}"] = {
            "n_clips": len(rows), "gan_tensor_shape": list(t.shape[1:]),
            "gan_tensor_range": [round(float(t.min()), 4), round(float(t.max()), 4)],
            "frac_4_8kHz_bins_at_floor": round(float((hi <= -0.999).float().mean()), 4),
            "frac_all_bins_at_floor": round(float((t <= -0.999).float().mean()), 4),
            "recon_shape_dtype_ok": bool(y.shape == xs.shape and y.dtype == np.float32),
            "recon_finite": bool(np.isfinite(y).all()),
            "recon_peak_max_abs_dev": round(float(np.abs(np.abs(y).max(1) - 1).max()), 6),
            "features_match_icbhi_shapes_dtypes": bool(feat_ok)}
    out["feature_shapes"] = {k: list(v[0]) for k, v in ref.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="runs/sprsound_check/validation.json")
    ap.add_argument("--skip-arrays", action="store_true")
    a = ap.parse_args()
    from .train import load_config
    root = project_path(load_config(project_path(CFG), ["data.task=1-2"])["data"]["processed_root"])
    res = {}
    if not a.skip_arrays:
        res["manifests"] = check_manifests(root)
    res["splits"] = check_splits()
    res["representation"] = check_representation()
    dst = project_path(a.out); dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("written:", dst.as_posix())


if __name__ == "__main__":
    main()
