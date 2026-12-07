"""ICBHI 2017: build preprocessing jobs (one per recording, one segment per breath cycle).

Expected files (anywhere inside data/raw//ICBHI, sub-folders allowed):
    <stem>.wav   e.g. 101_1b1_Al_sc_Meditron.wav
    <stem>.txt   rows of: start_sec  end_sec  crackle(0/1)  wheeze(0/1)
    ICBHI_challenge_train_test.txt   (official patient-wise split, "<stem>\t<train|test>")
"""
from __future__ import annotations

import random
from pathlib import Path

from ..config import get_paths
from ..labels import ICBHI_CLASSES, icbhi_label


def parse_filename(stem: str) -> dict:
    """101_1b1_Al_sc_Meditron -> patient, recording index, chest location, mode, device."""
    parts = stem.split("_")
    meta = {"patient_id": parts[0] if parts else stem}
    if len(parts) >= 5:
        meta.update(rec_index=parts[1], chest_loc=parts[2], acq_mode=parts[3], device=parts[4])
    return meta


def read_annotation(txt_path: Path) -> list[tuple[float, float, int, int]]:
    cycles = []
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if len(p) < 4:
                continue
            try:
                cycles.append((float(p[0]), float(p[1]), int(float(p[2])), int(float(p[3]))))
            except ValueError:
                continue
    return cycles


def load_official_split(icbhi_dir: Path, split_file_name: str) -> dict[str, str] | None:
    candidates = list(icbhi_dir.rglob(split_file_name))
    if not candidates:
        return None
    mapping = {}
    with open(candidates[0], "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.split()
            if len(p) >= 2:
                mapping[Path(p[0]).stem] = p[1].strip().lower()
    return mapping


def fallback_split(stems: list[str], ratio: float, seed: int) -> dict[str, str]:
    """Patient-wise random split (only used if the official split file is absent)."""
    patients = sorted({s.split("_")[0] for s in stems})
    random.Random(seed).shuffle(patients)
    n_train = int(round(len(patients) * ratio))
    train_p = set(patients[:n_train])
    return {s: ("train" if s.split("_")[0] in train_p else "test") for s in stems}


def collect_jobs(cfg: dict) -> list[dict]:
    root = get_paths(cfg)["icbhi"]
    wavs = {p.stem: p for p in root.rglob("*.wav")}
    txts = {p.stem: p for p in root.rglob("*.txt")}
    stems = sorted(s for s in wavs if s in txts)
    if not stems:
        raise FileNotFoundError(
            f"No ICBHI .wav/.txt pairs found in {root}. "
            "Copy the ICBHI database there (see README, step 4)."
        )

    split_map = load_official_split(root, cfg["icbhi"]["split_file_name"])
    if split_map is None:
        print(f"[WARN] Official split file '{cfg['icbhi']['split_file_name']}' not found. "
              "Using a patient-wise random fallback split - results will NOT be comparable "
              "with published numbers.")
        split_map = fallback_split(stems, cfg["icbhi"]["fallback_train_ratio"],
                                   cfg["icbhi"]["fallback_seed"])

    jobs = []
    for stem in stems:
        split = split_map.get(stem)
        if split not in ("train", "test"):
            print(f"[WARN] {stem}: not in split file, skipped.")
            continue
        segments = []
        for i, (st, en, c, w) in enumerate(read_annotation(txts[stem])):
            lid = icbhi_label(c, w)
            segments.append({
                "level": "cycle", "suffix": f"{i:03d}", "start_s": st, "end_s": en,
                "label_id": lid, "label_name": ICBHI_CLASSES[lid],
                "crackle": c, "wheeze": w,
            })
        jobs.append({
            "dataset": "icbhi", "split": split, "stem": stem,
            "wav_path": str(wavs[stem]), "meta": parse_filename(stem), "segments": segments,
        })
    return jobs
