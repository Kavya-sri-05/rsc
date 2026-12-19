"""Create augmented copies of TRAINING clips plus a manifest the existing loaders can read.

    python -m src.augment.generate --manifest data/merged/icbhi_real_only.csv --name icbhi_v1
    python -m src.augment.generate --manifest <csv> --name noise_only --ops noise     # ablation
    python -m src.augment.generate --manifest <csv> --name try --limit 20             # quick try

Output: data/augmented/<name>/{*.npy, manifest_train_augmented.csv, augment_config.yaml}.
Each row keeps its parent's label and patient_id (so patient-wise splits stay leak-free).
Load with: np.load(PROJECT_ROOT / row.data_root / row.npy_path)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from ..config import PROJECT_ROOT, get_paths, load_config, resolve
from .waveform import OPS, WaveformAugmenter, sample_rng, source_sample_rates


def raw_sample_rates(df: pd.DataFrame) -> dict[str, int]:
    """Original sample rates of the rows' source recordings (empty if raw data is absent)."""
    paths = get_paths(load_config())
    rates = source_sample_rates([paths[d] for d in set(df["dataset"]) if d in paths])
    found = df["source_file"].isin(rates.keys()).mean() if "source_file" in df else 0.0
    print(f"original sample rate found for {found:.0%} of clips")
    return rates


def check_training_rows(df: pd.DataFrame) -> None:
    if df.empty or set(df["split"]) != {"train"}:
        raise ValueError("Augmentation is training-only: every row must have split == 'train'")
    if not df["sample_id"].is_unique:
        raise ValueError("sample_id values must be unique")
    if "augmented" in df.columns and df["augmented"].astype(bool).any():
        raise ValueError("Input already contains augmented rows; use the original manifest")


def generate(df: pd.DataFrame, cfg: dict, out_dir: Path, copies: int = 1,
             ops: tuple[str, ...] = OPS, data_root: str = "data/processed",
             source_rates: dict[str, int] | None = None) -> pd.DataFrame:
    """``data_root`` is used only when the manifest has no data_root column.
    ``source_rates``: {source_file: original sample rate}, see raw_sample_rates."""
    check_training_rows(df)
    aug = WaveformAugmenter(cfg, ops)
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; choose another --name")
    out_dir.mkdir(parents=True)
    try:
        root_rel = out_dir.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        root_rel = out_dir.resolve().as_posix()

    rows = []
    for parent in tqdm(df.to_dict("records"), desc="Augmenting"):
        if parent["silent"]:
            continue
        x = np.load(resolve(parent.get("data_root", data_root)) / parent["npy_path"])
        for c in range(copies):
            rng = sample_rng(cfg["seed"], parent["sample_id"], c)
            sr0 = (source_rates or {}).get(parent.get("source_file"))
            y, info = aug(x.astype(np.float32), parent["orig_duration_sec"], rng,
                          parent["dataset"], sr0)
            sid = f"{parent['sample_id']}__aug{c}"
            np.save(out_dir / f"{sid}.npy", y)
            rows.append({**parent, **info, "sample_id": sid, "npy_path": f"{sid}.npy",
                         "data_root": root_rel, "augmented": True,
                         "parent_sample_id": parent["sample_id"]})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "manifest_train_augmented.csv", index=False)
    with open(out_dir / "augment_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "ops": list(ops), "copies": copies}, f)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True, help="training manifest (csv)")
    ap.add_argument("--name", required=True, help="output folder name under data/augmented/")
    ap.add_argument("--data-root", default="data/processed",
                    help="used only if the manifest has no data_root column")
    ap.add_argument("--config", default="configs/augment.yaml")
    ap.add_argument("--ops", nargs="+", choices=OPS, default=list(OPS))
    ap.add_argument("--copies", type=int, default=1, help="augmented copies per clip")
    ap.add_argument("--limit", type=int, default=None, help="random N clips only (quick test)")
    a = ap.parse_args()
    df = pd.read_csv(resolve(a.manifest))
    cfg = load_config(resolve(a.config))
    if a.limit:
        df = df.sample(min(a.limit, len(df)), random_state=cfg["seed"])
    out = generate(df, cfg, PROJECT_ROOT / "data" / "augmented" / a.name, a.copies,
                   tuple(a.ops), a.data_root, raw_sample_rates(df))
    print(f"\nreal clips: {len(df)}  augmented clips: {len(out)}")
    print("classes   :", out["label_name"].value_counts().to_dict())
    print("operations:", out["aug_ops"].value_counts().to_dict())
    print("written   :", f"data/augmented/{a.name}/manifest_train_augmented.csv")


if __name__ == "__main__":
    main()
