"""SPRSound support for the spectrogram-GAN pipeline (Module 1 Part 2).

Reuses Member 1's preprocessing output and label definitions unchanged (src/labels.py,
src/datasets/sprsound.py); nothing here re-labels raw annotations.

Task selection is EXPLICIT. The team has not fixed which SPRSound task the classifier uses, so
``data.task`` must be set (``--set data.task=1-2``); every entry point refuses to run otherwise.

    task  level   label column   classes (id order, from src/labels.py)
    1-1   event   label_binary   SPR_BINARY          Normal, Adventitious
    1-2   event   label_name     SPR_EVENT_CLASSES   Normal, Rhonchi, Wheeze, Stridor,
                                                     Coarse Crackle, Fine Crackle, Wheeze+Crackle
    2-1   record  label_3class   SPR_RECORD_3CLASS   Normal, Adventitious, Poor Quality
    2-2   record  label_name     SPR_RECORD_CLASSES  Normal, CAS, DAS, CAS & DAS, Poor Quality

For tasks 1-1 / 2-1 the split manifests written here carry the task label in
``label_id`` / ``label_name`` (the conditioning label) and keep Member 1's fine label in
``label_id_native`` / ``label_name_native``. Member 1's own manifests are never modified.

Protocol (official dataset protocol + patient-wise validation)
--------------------------------------------------------------
* Training pool = Member 1's ``train`` split (BioCAS 2022 training set).
* ``test2022`` (inter/intra), ``test2023`` and any later test year configured by Member 1 are
  the official test sets: they are never
  loaded as audio, never used for training, validation, model selection or tuning. Only their
  patient IDs (from file names / manifest ``patient_id``) are read, for the leakage guard.
* ``strict`` (default): train patients who also appear in any official test set are removed
  (the 2022 *intra-patient* test set shares patients with train by design), so GAN-train,
  validation and test are fully patient-disjoint.
* ``official``: the whole BioCAS 2022 train split is eligible (challenge-comparable; not
  patient-disjoint from the intra-patient test set).
* Validation = ~``val_fraction`` of the eligible patients, chosen by the same seeded
  patient-level stratified search as ICBHI (src.gan.splits). Classes with fewer than two
  eligible patients cannot be on both sides; they stay train-only and are listed in
  ``split_summary.json["val_optional_classes"]``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..labels import (SPR_BINARY, SPR_EVENT_CLASSES, SPR_RECORD_3CLASS, SPR_RECORD_CLASSES,
                      spr_event_binary, spr_record_3class)

TASKS: dict[str, dict] = {
    "1-1": {"level": "event", "column": "label_binary", "classes": list(SPR_BINARY)},
    "1-2": {"level": "event", "column": "label_name", "classes": list(SPR_EVENT_CLASSES)},
    "2-1": {"level": "record", "column": "label_3class", "classes": list(SPR_RECORD_3CLASS)},
    "2-2": {"level": "record", "column": "label_name", "classes": list(SPR_RECORD_CLASSES)},
}
TEST_SPLITS = ("test2022", "test2023")
LEVELS = ("event", "record")

PROTOCOL_DESCRIPTIONS = {
    "official": "SPRSound BioCAS 2022 train split (challenge protocol). Not patient-disjoint "
                "from the 2022 intra-patient test set.",
    "strict": "SPRSound BioCAS 2022 train split minus all recordings of patients who appear "
              "in test2022 (inter/intra) or test2023. Fully patient-disjoint train/val/test.",
}


def norm_pid(x) -> str:
    """Canonical patient-ID string (CSV readers may turn '00123' into 123 or 123.0)."""
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.lstrip("0") or "0"


def task_spec(cfg: dict) -> dict:
    task = cfg["data"].get("task")
    if task is None:
        raise ValueError("SPRSound needs an explicit classification task: set data.task to one of "
                         f"{sorted(TASKS)} (e.g. --set data.task=1-2). See src/specgan/sprsound.py.")
    task = str(task)
    if task not in TASKS:
        raise ValueError(f"Unknown SPRSound task {task!r}; choose from {sorted(TASKS)}")
    return {"task": task, **TASKS[task]}


def synthetic_label_columns(task: str) -> dict[str, dict]:
    """Derived label columns a synthetic row of each class must carry (Member 1 semantics)."""
    t = TASKS[task]
    out = {}
    for i, c in enumerate(t["classes"]):
        if task == "1-1":
            out[c] = {"label_binary": i}
        elif task == "1-2":
            out[c] = {"label_binary": spr_event_binary(i)}
        elif task == "2-1":
            out[c] = {"label_3class": i}
        else:
            out[c] = {"label_3class": spr_record_3class(i)}
    return out


def resolve_config(cfg: dict) -> dict:
    """Fill the task-dependent data fields in place (no-op for non-SPRSound configs)."""
    d = cfg["data"]
    if d.get("dataset", "icbhi") != "sprsound":
        return cfg
    t = task_spec(cfg)
    if d.get("classes") not in (None, t["classes"]):
        raise ValueError(f"data.classes {d['classes']} disagrees with task {t['task']} "
                         f"classes {t['classes']}; leave data.classes unset")
    d["task"] = t["task"]
    d["level"] = t["level"]
    d["classes"] = list(t["classes"])
    d["label_column"] = t["column"]
    d["manifest_train"] = f"sprsound/{t['level']}/manifest_train.csv"
    base = str(d.get("splits_dir_base", d.get("splits_dir", "data/splits/sprsound")))
    d["splits_dir_base"] = base
    d["splits_dir"] = f"{base}/task{t['task']}"
    d["synthetic_label_columns"] = synthetic_label_columns(t["task"])
    return cfg


def task_frame(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Member 1 manifest -> frame whose label_id/label_name are the task's labels."""
    t = TASKS[task]
    df = df.copy()
    if t["column"] == "label_name":
        unknown = set(df["label_name"]) - set(t["classes"])
        if unknown:
            raise ValueError(f"labels outside task {task}: {sorted(unknown)}")
        df["label_id"] = df["label_name"].map({c: i for i, c in enumerate(t["classes"])})
        return df
    if t["column"] not in df.columns:
        raise ValueError(f"manifest has no {t['column']} column (needed for task {task})")
    df["label_id_native"], df["label_name_native"] = df["label_id"], df["label_name"]
    ids = df[t["column"]].astype(int)
    if not ids.between(0, len(t["classes"]) - 1).all():
        raise ValueError(f"{t['column']} values outside 0..{len(t['classes']) - 1}")
    df["label_id"] = ids
    df["label_name"] = ids.map(dict(enumerate(t["classes"])))
    return df


def test_patients(processed_root: Path, raw_root: Path | None = None,
                  preprocess_cfg: dict | None = None) -> tuple[set[str], dict]:
    """Patient IDs of the official test sets (IDs only; no audio is read).

    Every non-``train`` split counts as test data (test2022, test2023 and any later year, e.g.
    test2024/test2025, that Member 1 adds to configs/preprocess.yaml). Sources, unioned: Member 1's
    processed ``manifest_<split>.csv`` files (``patient_id`` column only) at both levels, and the
    raw test wav/json file names parsed with Member 1's ``parse_filename``.
    Returns (ids, aggregate counts per source)."""
    from ..datasets.sprsound import parse_filename
    ids: set[str] = set()
    info: dict[str, int] = {}
    for level in LEVELS:
        for m in sorted((Path(processed_root) / "sprsound" / level).glob("manifest_*.csv")):
            split = m.stem[len("manifest_"):]
            if split == "train":
                continue
            p = pd.read_csv(m, usecols=["patient_id"], dtype=str)["patient_id"].dropna()
            ids |= {norm_pid(x) for x in p}
            info[f"manifest_{level}_{split}"] = int(p.nunique())
    if raw_root is not None and preprocess_cfg is not None:
        splits = preprocess_cfg.get("sprsound", {}).get("splits", {})
        for split in sorted(set(TEST_SPLITS) | set(splits) - {"train"}):
            spec = splits.get(split)
            if not spec:
                continue
            stems = set()
            for key in ("wav_dir", "json_dir"):
                folder = Path(raw_root) / spec[key]
                if folder.is_dir():
                    stems |= {f.stem for pat in ("*.wav", "*.json") for f in folder.rglob(pat)}
            if stems:
                found = {norm_pid(parse_filename(s)["patient_id"]) for s in stems}
                ids |= found
                info[f"raw_{split}"] = len(found)
    return ids, info


def build_splits(cfg: dict, protocol: str | None = None, write: bool = True) -> dict:
    """Patient-wise GAN-train / val split of the SPRSound training pool for ``data.task``."""
    from ..config import load_config as load_preprocess_config
    from ..gan.splits import split_training_frame
    from ..gan.utils import project_path

    resolve_config(cfg)
    d = cfg["data"]
    protocol = protocol or d["protocol"]
    t = task_spec(cfg)
    root = project_path(d["processed_root"])
    manifest = root / d["manifest_train"]
    if not manifest.exists():
        raise FileNotFoundError(
            f"{manifest} not found. Install SPRSound under data/raw/SPRSound and run Member 1's "
            "preprocessing first: python -m src.preprocess --dataset sprsound")
    raw = pd.read_csv(manifest, dtype={"patient_id": str})
    if set(raw["split"]) != {"train"}:
        raise ValueError("SPRSound training manifest contains non-training rows")
    df = task_frame(raw, t["task"])
    df["patient_id"] = df["patient_id"].map(norm_pid)

    pcfg = load_preprocess_config(project_path(d["preprocess_config"]))
    tp, tp_info = test_patients(root, project_path(pcfg["paths"]["sprsound_dir"]), pcfg)
    if protocol == "strict" and not tp:
        raise FileNotFoundError(
            "strict protocol needs the official SPRSound test patient IDs, but neither processed "
            "test manifests nor raw test folders were found; refusing to build a split that "
            "cannot be checked for patient leakage")

    counts = df.groupby("label_name")["patient_id"].nunique()
    absent = [c for c in t["classes"] if counts.get(c, 0) == 0]
    if absent:
        raise ValueError(f"task {t['task']}: classes with no training rows: {absent}")
    eligible = df if protocol == "official" else df[~df["patient_id"].isin(tp)]
    pc = eligible.groupby("label_name")["patient_id"].nunique()
    optional = [c for c in t["classes"] if pc.get(c, 0) < 2]
    if any(pc.get(c, 0) == 0 for c in t["classes"]):
        raise ValueError(f"protocol {protocol}: a class has no eligible patients "
                         f"({[c for c in t['classes'] if pc.get(c, 0) == 0]})")
    return split_training_frame(
        cfg, df, manifest, tp, protocol, write, PROTOCOL_DESCRIPTIONS,
        extra_summary={"dataset": "sprsound", "task": t["task"], "level": t["level"],
                       "label_column": t["column"], "n_test_patients": len(tp),
                       "test_patient_sources": tp_info},
        val_optional_classes=optional)
