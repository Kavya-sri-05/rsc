"""SPRSound: build preprocessing jobs from the wav + json pairs.

Event level  (Tasks 1-1 / 1-2): every annotated event is cut out using start/end (ms).
Record level (Tasks 2-1 / 2-2): the whole recording is one sample, label = record_annotation.

File naming: <patient>_<age>_<gender>_<location>_<recording>.wav / .json
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import get_paths
from ..labels import (
    SPR_EVENT_CLASSES, SPR_RECORD_CLASSES,
    spr_event_binary, spr_event_label, spr_record_3class, spr_record_label,
)


def parse_filename(stem: str) -> dict:
    p = stem.split("_")
    meta = {"patient_id": p[0]}
    if len(p) >= 5:
        meta.update(age=p[1], gender=p[2], location=p[3], rec_number=p[4])
    return meta


def _event_segments(ann: dict, stem: str) -> list[dict]:
    segs = []
    for i, ev in enumerate(ann.get("event_annotation", []) or []):
        lid = spr_event_label(ev.get("type", ""))
        if lid is None:
            print(f"[WARN] {stem}: unknown event type '{ev.get('type')}', skipped.")
            continue
        try:
            st, en = float(ev["start"]) / 1000.0, float(ev["end"]) / 1000.0  # ms -> s
        except (KeyError, ValueError):
            continue
        if en <= st:
            continue
        segs.append({
            "level": "event", "suffix": f"{i:03d}", "start_s": st, "end_s": en,
            "label_id": lid, "label_name": SPR_EVENT_CLASSES[lid],
            "label_binary": spr_event_binary(lid),
        })
    return segs


def _record_segment(ann: dict, stem: str) -> list[dict]:
    name = ann.get("record_annotation")
    lid = spr_record_label(name) if name else None
    if lid is None:
        return []  # some test json files have no record_annotation
    return [{
        "level": "record", "suffix": "", "start_s": None, "end_s": None,
        "label_id": lid, "label_name": SPR_RECORD_CLASSES[lid],
        "label_3class": spr_record_3class(lid),
    }]


def collect_jobs(cfg: dict, levels: list[str] | None = None) -> list[dict]:
    root = get_paths(cfg)["sprsound"]
    levels = levels or cfg["sprsound"]["levels"]
    jobs, found_any = [], False

    for split, spec in cfg["sprsound"]["splits"].items():
        wav_dir, json_dir = root / spec["wav_dir"], root / spec["json_dir"]
        if not wav_dir.is_dir() or not json_dir.is_dir():
            print(f"[WARN] SPRSound split '{split}' skipped (missing folder): "
                  f"{wav_dir} / {json_dir}")
            continue
        wavs = {p.stem: p for p in wav_dir.rglob("*.wav")}
        jsons = {p.stem: p for p in json_dir.rglob("*.json")}
        for stem in sorted(wavs):
            if stem not in jsons:
                print(f"[WARN] {stem}: no json annotation, skipped.")
                continue
            with open(jsons[stem], "r", encoding="utf-8") as f:
                ann = json.load(f)
            segments = []
            if "event" in levels:
                segments += _event_segments(ann, stem)
            if "record" in levels:
                segments += _record_segment(ann, stem)
            if not segments:
                continue
            meta = parse_filename(stem)
            # test2022 has inter-/intra-subject sub-folders
            sub = jsons[stem].parent.name.lower()
            if "inter" in sub or "intra" in sub:
                meta["subset"] = "inter" if "inter" in sub else "intra"
            jobs.append({
                "dataset": "sprsound", "split": split, "stem": stem,
                "wav_path": str(wavs[stem]), "meta": meta, "segments": segments,
            })
            found_any = True

    if not found_any:
        raise FileNotFoundError(
            f"No SPRSound wav/json pairs found under {root}. "
            "Copy the SPRSound repository there (see README, step 4)."
        )
    return jobs
