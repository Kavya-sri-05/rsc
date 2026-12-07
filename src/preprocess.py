"""Module 1 pipeline: resample -> breath-cycle segmentation -> length fixing -> normalisation.

Usage (from project root):
    python -m src.preprocess --dataset icbhi
    python -m src.preprocess --dataset sprsound
    python -m src.preprocess --dataset all --workers 4
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .audio_utils import load_audio, process_segment, slice_audio
from .config import get_paths, load_config
from .datasets import icbhi, sprsound


def process_job(job: dict, audio_cfg: dict, out_root: str) -> tuple[list[dict], list[dict]]:
    """Process one recording -> list of manifest rows, list of skipped items."""
    out_root = Path(out_root)
    sr = audio_cfg["target_sr"]
    min_len = int(audio_cfg["min_segment_sec"] * sr)
    rows, skipped = [], []

    try:
        y = load_audio(job["wav_path"], sr)                     # 1) load + resample
    except Exception as e:  # corrupted / unreadable file
        return [], [{"source": job["stem"], "reason": f"load error: {e}"}]

    for seg in job["segments"]:
        if seg["start_s"] is None:                              # record level: whole file
            x_seg, start_s, end_s = y, 0.0, len(y) / sr
        else:                                                   # 2) breath-cycle / event cut
            x_seg = slice_audio(y, sr, seg["start_s"], seg["end_s"])
            start_s, end_s = seg["start_s"], seg["end_s"]
        if len(x_seg) < min_len:
            skipped.append({"source": job["stem"], "reason": "segment too short"})
            continue

        orig_dur = len(x_seg) / sr
        x, flags = process_segment(x_seg, audio_cfg)            # 3) fix length 4) normalise

        sample_id = f"{job['stem']}_{seg['suffix']}" if seg["suffix"] else job["stem"]
        rel = Path(job["dataset"]) / seg["level"] / job["split"] / f"{sample_id}.npy"
        (out_root / rel).parent.mkdir(parents=True, exist_ok=True)
        np.save(out_root / rel, x)

        row = {
            "sample_id": sample_id, "npy_path": rel.as_posix(),
            "dataset": job["dataset"], "level": seg["level"], "split": job["split"],
            "source_file": Path(job["wav_path"]).name,
            "start_sec": round(start_s, 4), "end_sec": round(end_s, 4),
            "orig_duration_sec": round(orig_dur, 4),
            **flags,
            **{k: v for k, v in seg.items()
               if k.startswith("label") or k in ("crackle", "wheeze")},
            **job["meta"],
        }
        rows.append(row)
    return rows, skipped


def run_pipeline(cfg: dict, dataset: str = "all", workers: int = 1,
                 limit: int | None = None) -> pd.DataFrame:
    paths = get_paths(cfg)
    out_root = paths["processed"]
    out_root.mkdir(parents=True, exist_ok=True)

    jobs = []
    if dataset in ("icbhi", "all"):
        j = icbhi.collect_jobs(cfg)
        jobs += j[:limit] if limit else j
    if dataset in ("sprsound", "all"):
        j = sprsound.collect_jobs(cfg)
        jobs += j[:limit] if limit else j
    print(f"Recordings to process: {len(jobs)}")

    all_rows, all_skipped = [], []
    audio_cfg = cfg["audio"]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(process_job, j, audio_cfg, str(out_root)) for j in jobs]
            for f in tqdm(futs, desc="Processing"):
                r, s = f.result()
                all_rows += r
                all_skipped += s
    else:
        for j in tqdm(jobs, desc="Processing"):
            r, s = process_job(j, audio_cfg, str(out_root))
            all_rows += r
            all_skipped += s

    df = pd.DataFrame(all_rows)
    if df.empty:
        print("[WARN] Nothing was processed.")
        return df

    # one manifest per (dataset, level, split)
    for (ds, level, split), g in df.groupby(["dataset", "level", "split"]):
        mpath = out_root / ds / level / f"manifest_{split}.csv"
        g.sort_values("sample_id").to_csv(mpath, index=False)

    _print_summary(df, all_skipped, out_root)
    return df


def _print_summary(df: pd.DataFrame, skipped: list[dict], out_root: Path) -> None:
    print("\n================ SUMMARY ================")
    for (ds, level, split), g in df.groupby(["dataset", "level", "split"]):
        counts = dict(Counter(g["label_name"]))
        print(f"{ds:9s} {level:7s} {split:9s} n={len(g):5d}  "
              f"padded={int(g['padded'].sum())} truncated={int(g['truncated'].sum())} "
              f"silent={int(g['silent'].sum())}")
        print(f"          classes: {counts}")
    if skipped:
        print(f"\nSkipped {len(skipped)} item(s). First few: {skipped[:5]}")
    print(f"\nOutput folder: {out_root}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Module 1: dataset preparation + preprocessing")
    ap.add_argument("--dataset", choices=["icbhi", "sprsound", "all"], default="all")
    ap.add_argument("--config", default=None, help="path to YAML config")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes")
    ap.add_argument("--limit", type=int, default=None,
                    help="process only the first N recordings per dataset (quick test)")
    args = ap.parse_args()
    run_pipeline(load_config(args.config), args.dataset, args.workers, args.limit)


if __name__ == "__main__":
    main()
