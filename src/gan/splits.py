"""Training-data protocols and the patient-wise validation split for GAN experiments.

Protocols (selected with ``data.protocol`` in configs/gan_icbhi.yaml)
--------------------------------------------------------------------
official : every cycle of the official ICBHI *train* partition is eligible. This matches the
           published benchmark protocol, but the official split is NOT fully patient-disjoint:
           some patients have recordings in both train and test.
strict   : as ``official`` but every training cycle from a patient who also appears in the
           official *test* partition is removed. Train/val/test are then fully patient-disjoint.

In both protocols the official test partition is left exactly as it is: it is never loaded,
modified or used. Only the *set of test patient IDs* is read from the official split file.

Validation: about ``val_fraction`` of the eligible training patients are held out with a seeded,
patient-level stratified random search so every class is present in both parts and the
per-class share of cycles in validation is as close as possible to ``val_fraction``.

CLI:
    python -m src.gan.splits --config configs/gan_icbhi.yaml [--protocol strict|official]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config as load_preprocess_config
from ..datasets.icbhi import load_official_split
from .utils import file_sha256, load_gan_config, project_path, write_json

PROTOCOL_DESCRIPTIONS = {
    "official": "Official ICBHI train partition (benchmark-comparable). Not fully "
                "patient-disjoint from the official test partition.",
    "strict": "Official ICBHI train partition minus all cycles of patients that also appear "
              "in the official test partition. Fully patient-disjoint train/val/test.",
}


# ----------------------------------------------------------------------------- helpers
def _pid(series: pd.Series) -> pd.Series:
    """Patient IDs as strings (manifests store ints, the split file stores strings)."""
    return series.astype(str)


def official_partition_patients(icbhi_dir: Path, split_file_name: str) -> dict[str, set[str]]:
    """Patient IDs per official partition, read from the official split file (IDs only)."""
    mapping = load_official_split(icbhi_dir, split_file_name)
    if mapping is None:
        raise FileNotFoundError(f"Official split file {split_file_name} not found in {icbhi_dir}")
    out: dict[str, set[str]] = {"train": set(), "test": set()}
    for stem, part in mapping.items():
        out.setdefault(part, set()).add(stem.split("_")[0])
    return out


def eligible_training_rows(train_df: pd.DataFrame, protocol: str,
                           test_patients: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (eligible, excluded) rows of the official training manifest."""
    if protocol not in PROTOCOL_DESCRIPTIONS:
        raise ValueError(f"Unknown protocol {protocol!r}; choose from {list(PROTOCOL_DESCRIPTIONS)}")
    if set(train_df["split"]) != {"train"}:
        raise ValueError("Training manifest contains non-training rows")
    if protocol == "official":
        return train_df.copy(), train_df.iloc[0:0].copy()
    mask = _pid(train_df["patient_id"]).isin(test_patients)
    return train_df[~mask].copy(), train_df[mask].copy()


def choose_val_patients(df: pd.DataFrame, classes: list[str], val_fraction: float, seed: int,
                        n_candidates: int = 20000, min_val_per_class: int | np.ndarray = 1,
                        min_train_per_class: int = 1) -> tuple[list[str], dict]:
    """Seeded patient-level stratified random search.

    Draws ``n_candidates`` random patient subsets of size round(val_fraction * n_patients) and
    keeps the one minimising the worst per-class deviation of (val cycles / all cycles) from
    ``val_fraction``, subject to every class having enough cycles on both sides.
    """
    counts = (df.assign(pid=_pid(df["patient_id"]))
                .groupby("pid")["label_name"].value_counts().unstack(fill_value=0)
                .reindex(columns=classes, fill_value=0).sort_index())
    patients = counts.index.to_numpy()
    m = counts.to_numpy()
    total = m.sum(0)
    n_val = max(1, int(round(val_fraction * len(patients))))

    rng = np.random.default_rng(seed)
    cand = np.stack([rng.choice(len(patients), n_val, replace=False) for _ in range(n_candidates)])
    val_counts = m[cand].sum(1)                                   # (n_candidates, C)
    train_counts = total - val_counts
    frac = val_counts / total
    feasible = ((val_counts >= min_val_per_class) & (train_counts >= min_train_per_class)).all(1)
    if not feasible.any():
        raise RuntimeError("No candidate validation split satisfies the class constraints")
    # classes allowed to be absent from validation (min_val 0) do not drive the score
    scored = np.broadcast_to(np.asarray(min_val_per_class) > 0, (len(classes),))
    if not scored.any():
        scored = np.ones(len(classes), bool)
    score = np.abs(frac - val_fraction)[:, scored].max(1)
    score[~feasible] = np.inf
    best = int(np.argmin(score))                                  # first best -> deterministic
    val_patients = sorted(patients[cand[best]].tolist())
    info = {
        "n_patients_eligible": int(len(patients)),
        "n_val_patients": int(n_val),
        "n_candidates": int(n_candidates),
        "n_feasible_candidates": int(feasible.sum()),
        "max_abs_class_fraction_deviation": float(score[best]),
        "val_class_fraction": {c: round(float(f), 4) for c, f in zip(classes, frac[best])},
    }
    return val_patients, info


def _class_counts(df: pd.DataFrame, classes: list[str]) -> dict[str, int]:
    vc = df["label_name"].value_counts()
    return {c: int(vc.get(c, 0)) for c in classes}


def _patients_per_class(df: pd.DataFrame, classes: list[str]) -> dict[str, int]:
    return {c: int(_pid(df.loc[df["label_name"].eq(c), "patient_id"]).nunique()) for c in classes}


# ----------------------------------------------------------------------------- main API
def split_dir(cfg: dict, protocol: str | None = None) -> Path:
    d = cfg["data"]
    protocol = protocol or d["protocol"]
    tag = f"{protocol}_val{int(round(d['val_fraction'] * 100))}_seed{d['split_seed']}"
    return project_path(d["splits_dir"]) / tag


def build_splits(cfg: dict, protocol: str | None = None, write: bool = True) -> dict:
    """Create ICBHI GAN-train / validation manifests for one protocol and verify them."""
    d = cfg["data"]
    manifest = project_path(d["processed_root"]) / d["manifest_train"]
    pcfg = load_preprocess_config(project_path(d["preprocess_config"]))
    parts = official_partition_patients(project_path(pcfg["paths"]["icbhi_dir"]),
                                        pcfg["icbhi"]["split_file_name"])
    return split_training_frame(cfg, pd.read_csv(manifest), manifest, parts["test"],
                                protocol, write)


def split_training_frame(cfg: dict, train_df: pd.DataFrame, manifest: Path,
                         test_patients: set[str], protocol: str | None = None,
                         write: bool = True, protocol_descriptions: dict | None = None,
                         extra_summary: dict | None = None,
                         val_optional_classes: list[str] | None = None) -> dict:
    """Dataset-independent core: eligible rows -> patient-wise GAN-train / val split.

    ``test_patients`` are the patient IDs of the dataset's held-out test partition(s); only the
    IDs are needed. ``val_optional_classes`` may be absent from validation (classes with too
    few patients to appear on both sides); every other class must be present in both parts.
    """
    d = cfg["data"]
    protocol = protocol or d["protocol"]
    classes = list(d["classes"])
    descriptions = protocol_descriptions or PROTOCOL_DESCRIPTIONS
    optional = set(val_optional_classes or [])

    eligible, excluded = eligible_training_rows(train_df, protocol, test_patients)
    min_val = np.array([0 if c in optional else 1 for c in classes])
    val_patients, search = choose_val_patients(
        eligible, classes, d["val_fraction"], d["split_seed"],
        n_candidates=d.get("split_candidates", 20000), min_val_per_class=min_val)
    is_val = _pid(eligible["patient_id"]).isin(val_patients)
    gan_train, val = eligible[~is_val].copy(), eligible[is_val].copy()

    p_tr, p_val = set(_pid(gan_train["patient_id"])), set(_pid(val["patient_id"]))
    checks = {
        "train_val_patient_overlap": len(p_tr & p_val),
        "val_test_patient_overlap": len(p_val & test_patients),
        "train_test_patient_overlap": len(p_tr & test_patients),
        "all_classes_in_train": all(v > 0 for v in _class_counts(gan_train, classes).values()),
        "all_classes_in_val": all(v > 0 for c, v in _class_counts(val, classes).items()
                                  if c not in optional),
        "rows_conserved": len(gan_train) + len(val) + len(excluded) == len(train_df),
    }
    # hard guarantees (independent of protocol)
    assert checks["train_val_patient_overlap"] == 0, "train/val patient overlap"
    assert checks["all_classes_in_train"] and checks["all_classes_in_val"], "missing class"
    assert checks["rows_conserved"], "rows lost while splitting"
    if protocol == "strict":
        assert checks["train_test_patient_overlap"] == 0 and checks["val_test_patient_overlap"] == 0

    summary = {
        "protocol": protocol,
        "protocol_description": descriptions[protocol],
        "processed_root": d["processed_root"],
        "source_manifest": d["manifest_train"],
        "source_manifest_sha256": file_sha256(manifest),
        "val_fraction_target": d["val_fraction"],
        "split_seed": d["split_seed"],
        "search": search,
        "n_rows": {"official_train": len(train_df), "excluded": len(excluded),
                   "gan_train": len(gan_train), "val": len(val)},
        "n_patients": {"official_train": int(_pid(train_df["patient_id"]).nunique()),
                       "excluded": int(_pid(excluded["patient_id"]).nunique()),
                       "gan_train": len(p_tr), "val": len(p_val)},
        "class_counts": {"official_train": _class_counts(train_df, classes),
                         "excluded": _class_counts(excluded, classes),
                         "gan_train": _class_counts(gan_train, classes),
                         "val": _class_counts(val, classes)},
        "patients_per_class": {"gan_train": _patients_per_class(gan_train, classes),
                               "val": _patients_per_class(val, classes)},
        "checks": checks,
    }
    if optional:
        summary["val_optional_classes"] = sorted(optional)
    if extra_summary:
        summary.update(extra_summary)
    if write:
        out = split_dir(cfg, protocol)
        out.mkdir(parents=True, exist_ok=True)
        gan_train.sort_values("sample_id").to_csv(out / "gan_train.csv", index=False)
        val.sort_values("sample_id").to_csv(out / "val.csv", index=False)
        excluded.sort_values("sample_id").to_csv(out / "excluded.csv", index=False)
        write_json(out / "split_summary.json", summary)
        summary["output_dir"] = out.as_posix()
    return summary


def load_split(cfg: dict, protocol: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load (gan_train, val, summary) for a protocol; raise if the split was never built."""
    import json
    out = split_dir(cfg, protocol)
    if not (out / "split_summary.json").exists():
        raise FileNotFoundError(f"Split not built yet: {out}. Run python -m src.gan.splits")
    with open(out / "split_summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    return pd.read_csv(out / "gan_train.csv"), pd.read_csv(out / "val.csv"), summary


def _print_summary(s: dict) -> None:
    print(f"\n=== protocol: {s['protocol']} ===\n{s['protocol_description']}")
    print("rows     :", s["n_rows"])
    print("patients :", s["n_patients"])
    for k, v in s["class_counts"].items():
        print(f"classes  {k:15s}: {v}")
    print("patients/class gan_train:", s["patients_per_class"]["gan_train"])
    print("patients/class val      :", s["patients_per_class"]["val"])
    print("val class fraction      :", s["search"]["val_class_fraction"],
          f"(max dev {s['search']['max_abs_class_fraction_deviation']:.4f})")
    print("checks   :", s["checks"])
    if "output_dir" in s:
        print("written  :", s["output_dir"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Build GAN train/val splits (training data only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--protocol", choices=["strict", "official", "both"], default="both")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides section.key=value")
    args = ap.parse_args()
    cfg = load_gan_config(args.config, args.set)
    for p in (["strict", "official"] if args.protocol == "both" else [args.protocol]):
        _print_summary(build_splits(cfg, p))


if __name__ == "__main__":
    main()
