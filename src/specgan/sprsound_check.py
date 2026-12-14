"""Aggregate-only audit of the raw SPRSound release against Member 1's configuration.

    python -m src.specgan.sprsound_check [--out runs/sprsound_check/dataset_check.json]

Reads JSON annotations and WAV *headers* (soundfile.info; no audio decoding) for every split in
configs/preprocess.yaml. Reports counts only: no file names, patient IDs or per-recording data
are printed or written. Checks wav/json pairing, JSON validity, record/event label vocabulary
against Member 1's src/labels.py, event timing (start/end in ms), WAV format, file-name format
and patient overlap between the training split and the official test splits.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import get_paths, load_config
from ..labels import spr_event_label, spr_record_label
from .sprsound import norm_pid


def _pct(a) -> dict:
    a = np.asarray(a, float)
    if not len(a):
        return {}
    q = np.percentile(a, [0, 5, 50, 95, 100])
    return dict(zip(["min", "p05", "median", "p95", "max"], [round(float(x), 3) for x in q]))


def audit(cfg: dict) -> dict:
    import soundfile as sf
    root = get_paths(cfg)["sprsound"]
    out: dict = {"splits": {}}
    patients: dict[str, set[str]] = {}
    for split, spec in cfg["sprsound"]["splits"].items():
        wd, jd = root / spec["wav_dir"], root / spec["json_dir"]
        wavs = {p.stem: p for p in wd.rglob("*.wav")} if wd.is_dir() else {}
        jsons = {p.stem: p for p in jd.rglob("*.json")} if jd.is_dir() else {}
        r: dict = {"n_wav": len(wavs), "n_json": len(jsons),
                   "wav_without_json": len(set(wavs) - set(jsons)),
                   "json_without_wav": len(set(jsons) - set(wavs)),
                   "duplicate_stems": len(list(wd.rglob("*.wav"))) - len(wavs) if wd.is_dir() else 0}
        subsets = Counter(p.parent.name for p in jsons.values() if p.parent != jd)
        if subsets:
            r["json_subfolders"] = dict(subsets)
        bad_json, rec, ev_types, unknown_ev, unknown_rec = 0, Counter(), Counter(), Counter(), Counter()
        no_rec, n_events, bad_time, beyond, ev_dur = 0, 0, 0, 0, []
        sr, ch, subtype, dur, unreadable, bad_name = Counter(), Counter(), Counter(), [], 0, 0
        pids = set()
        for stem in sorted(set(wavs) & set(jsons)):
            parts = stem.split("_")
            if len(parts) != 5:
                bad_name += 1
            pids.add(norm_pid(parts[0]))
            try:
                info = sf.info(str(wavs[stem]))
                sr[info.samplerate] += 1; ch[info.channels] += 1; subtype[info.subtype] += 1
                d = info.frames / info.samplerate; dur.append(d)
            except Exception:
                unreadable += 1; d = None
            try:
                ann = json.loads(jsons[stem].read_text(encoding="utf-8"))
            except Exception:
                bad_json += 1; continue
            name = ann.get("record_annotation")
            if not name:
                no_rec += 1
            elif spr_record_label(name) is None:
                unknown_rec[name] += 1
            else:
                rec[name] += 1
            for e in ann.get("event_annotation", []) or []:
                n_events += 1
                t = e.get("type", "")
                if spr_event_label(t) is None:
                    unknown_ev[t] += 1
                else:
                    ev_types[t] += 1
                try:
                    st, en = float(e["start"]) / 1000, float(e["end"]) / 1000
                except (KeyError, TypeError, ValueError):
                    bad_time += 1; continue
                if en <= st:
                    bad_time += 1; continue
                ev_dur.append(en - st)
                if d is not None and en > d + 0.05:
                    beyond += 1
        patients[split] = pids
        r.update({
            "n_patients": len(pids), "bad_filename_format": bad_name, "unreadable_wav": unreadable,
            "invalid_json": bad_json, "sample_rates": dict(sr), "channels": dict(ch),
            "subtypes": dict(subtype), "duration_sec": _pct(dur),
            "record_annotation": dict(rec), "missing_record_annotation": no_rec,
            "unknown_record_labels": dict(unknown_rec),
            "n_events": n_events, "event_types": dict(ev_types),
            "unknown_event_types": dict(unknown_ev), "events_bad_start_end": bad_time,
            "events_ending_after_audio": beyond, "event_duration_sec": _pct(ev_dur),
            "events_shorter_than_8s": round(float(np.mean(np.array(ev_dur) < 8.0)), 4) if ev_dur else None,
        })
        out["splits"][split] = r
    tr = patients.get("train", set())
    out["patient_overlap_with_train"] = {s: len(p & tr) for s, p in patients.items() if s != "train"}
    tests = set().union(*[p for s, p in patients.items() if s != "train"]) if len(patients) > 1 else set()
    out["train_patients_in_any_test"] = len(tr & tests)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="runs/sprsound_check/dataset_check.json")
    a = ap.parse_args()
    from ..gan.utils import project_path
    res = audit(load_config(a.config))
    dst = project_path(a.out); dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1)); print("written:", dst.as_posix())


if __name__ == "__main__":
    main()
