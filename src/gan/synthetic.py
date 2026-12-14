"""Manifest schema and provenance for GAN-generated (synthetic) training samples.

Synthetic rows use the same columns as the real ICBHI cycle manifest (so later modules can
load them with the same code) plus explicit provenance columns:

    synthetic=True, patient_id=<null>, source_file=<null>, generator_run, generator_step,
    generator_checkpoint_sha256, generator_config_hash, data_protocol, data_fingerprint_sha,
    gen_seed, latent_index, created_utc

``patient_id`` is null so synthetic rows can never be grouped with, or mistaken for, a real
patient in a patient-wise split. ``sample_id`` is globally unique:
``syn-icbhi-<run>-s<step>-<class>-<seed>-<index>``.
Synthetic samples are training-only augmentation: ``split`` is always "train".
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

REAL_COLUMNS = ["sample_id", "npy_path", "dataset", "level", "split", "source_file",
                "start_sec", "end_sec", "orig_duration_sec", "padded", "truncated", "silent",
                "label_id", "label_name", "crackle", "wheeze", "patient_id", "rec_index",
                "chest_loc", "acq_mode", "device"]
PROVENANCE_COLUMNS = ["synthetic", "generator_run", "generator_step",
                      "generator_checkpoint_sha256", "generator_config_hash", "data_protocol",
                      "data_fingerprint_sha", "gen_seed", "latent_index", "created_utc"]
SYNTHETIC_COLUMNS = REAL_COLUMNS + PROVENANCE_COLUMNS
# dataset-independent part of Member 1's manifests (ICBHI and SPRSound)
CORE_COLUMNS = ["sample_id", "npy_path", "dataset", "level", "split", "source_file",
                "start_sec", "end_sec", "orig_duration_sec", "padded", "truncated", "silent",
                "label_id", "label_name", "patient_id"]

# ICBHI label -> (crackle, wheeze) flags, inverse of src.labels.icbhi_label
ICBHI_FLAGS = {"Normal": (0, 0), "Crackle": (1, 0), "Wheeze": (0, 1), "Both": (1, 1)}


def synthetic_sample_id(run: str, step: int, label_name: str, seed: int, index: int,
                        dataset: str = "icbhi") -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in label_name.lower())
    return f"syn-{dataset}-{run}-s{step}-{slug}-{seed}-{index:06d}"


def fingerprint_sha(fp: dict) -> str:
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:16]


def make_rows(*, run: str, step: int, label_name: str, label_id: int, seed: int,
              indices: list[int], npy_paths: list[str], silent: list[bool], ckpt_sha: str,
              config_hash: str, protocol: str, data_fp: dict, duration_sec: float,
              dataset: str = "icbhi", level: str = "cycle",
              label_columns: dict | None = None) -> list[dict]:
    """``label_columns``: dataset-specific derived label columns for this class (e.g.
    {"label_binary": 1} for SPRSound events). Default (ICBHI): crackle / wheeze flags."""
    if label_columns is None:
        if dataset != "icbhi":
            raise ValueError("label_columns is required for datasets other than icbhi")
        crackle, wheeze = ICBHI_FLAGS[label_name]
        label_columns = {"crackle": crackle, "wheeze": wheeze}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for i, p, s in zip(indices, npy_paths, silent):
        rows.append({
            "sample_id": synthetic_sample_id(run, step, label_name, seed, i, dataset), "npy_path": p,
            "dataset": dataset, "level": level, "split": "train", "source_file": None,
            "start_sec": 0.0, "end_sec": duration_sec, "orig_duration_sec": duration_sec,
            "padded": False, "truncated": False, "silent": bool(s),
            "label_id": label_id, "label_name": label_name, **label_columns,
            "patient_id": None, "rec_index": None, "chest_loc": None, "acq_mode": None,
            "device": None, "synthetic": True, "generator_run": run, "generator_step": step,
            "generator_checkpoint_sha256": ckpt_sha, "generator_config_hash": config_hash,
            "data_protocol": protocol, "data_fingerprint_sha": fingerprint_sha(data_fp),
            "gen_seed": seed, "latent_index": i, "created_utc": now,
        })
    return rows


def validate_synthetic_manifest(df: pd.DataFrame) -> None:
    """Raise if a synthetic manifest violates the schema / provenance rules."""
    is_icbhi = set(df.get("dataset", ["icbhi"])) <= {"icbhi"}
    required = SYNTHETIC_COLUMNS if is_icbhi else CORE_COLUMNS + PROVENANCE_COLUMNS
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if not df["synthetic"].astype(bool).all():
        raise ValueError("All rows must have synthetic=True")
    if df["patient_id"].notna().any():
        raise ValueError("Synthetic rows must have a null patient_id")
    if not df["sample_id"].is_unique:
        raise ValueError("Synthetic sample_id values must be unique")
    if set(df["split"]) != {"train"}:
        raise ValueError("Synthetic samples are training-only")
    if df[["generator_run", "generator_checkpoint_sha256"]].isna().any().any():
        raise ValueError("Missing generator provenance")


def label_ids_consistent(df: pd.DataFrame, classes: list[str]) -> bool:
    return bool(np.array_equal(df["label_id"].to_numpy(),
                               df["label_name"].map({c: i for i, c in enumerate(classes)}).to_numpy()))
