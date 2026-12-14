"""Class-imbalance analysis of the GAN training split (aggregate statistics only).

    python -m src.gan.analysis --config configs/gan_icbhi.yaml [--protocol strict]

Reports, per class: cycle count and share, imbalance ratio to the majority class, number of
patients, how concentrated the class is in its top-k patients, recording-device mix, original
cycle duration and padding rate, and the synthetic deficit needed to reach target ratios.
Writes ``imbalance_report.json`` next to the split files. No per-patient output is produced.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .splits import load_split, split_dir
from .utils import load_gan_config, write_json


def imbalance_report(df: pd.DataFrame, classes: list[str], top_k: int = 5,
                     target_ratios: tuple[float, ...] = (0.5, 1.0)) -> dict:
    counts = df["label_name"].value_counts().reindex(classes, fill_value=0)
    majority = int(counts.max())
    pid = df["patient_id"].astype(str)
    out: dict = {"n_rows": int(len(df)), "n_patients": int(pid.nunique()),
                 "majority_class": str(counts.idxmax()), "classes": {}}
    for c in classes:
        sub = df[df["label_name"].eq(c)]
        n = int(len(sub))
        per_patient = sub["patient_id"].astype(str).value_counts()
        dur = sub["orig_duration_sec"].to_numpy() if n else np.array([np.nan])
        out["classes"][c] = {
            "count": n,
            "share": round(n / max(len(df), 1), 4),
            "imbalance_ratio_majority_to_class": round(majority / n, 3) if n else None,
            "n_patients": int(per_patient.size),
            f"top{top_k}_patient_share": round(float(per_patient.head(top_k).sum()) / n, 4) if n else None,
            "max_single_patient_share": round(float(per_patient.max()) / n, 4) if n else None,
            "device_mix": {k: int(v) for k, v in sub["device"].value_counts().items()},
            "orig_duration_sec": {q: round(float(np.nanquantile(dur, p)), 3)
                                  for q, p in (("p05", .05), ("median", .5), ("p95", .95))},
            "padded_rate": round(float(sub["padded"].mean()), 4) if n else None,
            "synthetic_needed": {f"to_{r:g}x_majority": max(0, int(np.ceil(r * majority)) - n)
                                 for r in target_ratios},
        }
    weights = {c: (len(df) / (len(classes) * out["classes"][c]["count"]))
               if out["classes"][c]["count"] else 0.0 for c in classes}
    out["balanced_sampling_class_weights"] = {c: round(w, 4) for c, w in weights.items()}
    return out


def _print(name: str, rep: dict) -> None:
    print(f"\n=== {name}: {rep['n_rows']} cycles, {rep['n_patients']} patients ===")
    hdr = f"{'class':8s} {'count':>6s} {'share':>6s} {'ratio':>6s} {'pats':>5s} {'top5':>6s} {'max1':>6s} {'med_s':>6s} {'need1x':>7s}"
    print(hdr)
    for c, r in rep["classes"].items():
        print(f"{c:8s} {r['count']:6d} {r['share']:6.3f} {r['imbalance_ratio_majority_to_class'] or 0:6.2f} "
              f"{r['n_patients']:5d} {r['top5_patient_share'] or 0:6.3f} {r['max_single_patient_share'] or 0:6.3f} "
              f"{r['orig_duration_sec']['median']:6.2f} {r['synthetic_needed']['to_1x_majority']:7d}")
    print("device mix:", {c: r["device_mix"] for c, r in rep["classes"].items()})
    print("balanced-sampling weights:", rep["balanced_sampling_class_weights"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Class-imbalance analysis (aggregate only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--protocol", choices=["strict", "official"], default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_gan_config(args.config, args.set)
    classes = cfg["data"]["classes"]
    gan_train, val, summary = load_split(cfg, args.protocol)
    report = {"protocol": summary["protocol"],
              "gan_train": imbalance_report(gan_train, classes),
              "val": imbalance_report(val, classes)}
    _print(f"{summary['protocol']} / gan_train", report["gan_train"])
    _print(f"{summary['protocol']} / val", report["val"])
    out = split_dir(cfg, args.protocol) / "imbalance_report.json"
    write_json(out, report)
    print("\nwritten:", out.as_posix())


if __name__ == "__main__":
    main()
