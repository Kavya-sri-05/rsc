"""Generate VTLP copies from a training manifest.

Example:
  python -m src.augment.vtlp_generate --manifest data/merged/icbhi_real_only.csv --name icbhi_vtlp
  python -m src.augment.vtlp_generate --manifest data/augmented/icbhi_v1/manifest_train_augmented.csv --name icbhi_v1_plus_vtlp
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from ..config import PROJECT_ROOT
from .vtlp import vtlp_augment


def _resolve_audio_path(row: pd.Series) -> Path:
    p = Path(str(row["npy_path"]))

    if p.is_absolute():
        return p

    data_root = row.get("data_root", ".")

    if pd.isna(data_root) or not str(data_root).strip():
        data_root = "."

    root = Path(str(data_root))

    if not root.is_absolute():
        root = PROJECT_ROOT / root

    candidate = root / p

    if candidate.exists():
        return candidate

    # SPRSound manifests store paths relative to processed_root.
    sprsound_candidate = PROJECT_ROOT / "data" / "processed" / p

    if sprsound_candidate.exists():
        return sprsound_candidate

    raise FileNotFoundError(
        f"Audio file not found. Checked:\n"
        f"1. {candidate}\n"
        f"2. {sprsound_candidate}"
    )


def generate(manifest: str, name: str, config_path: str = "configs/vtlp.yaml",
             limit: int | None = None, seed: int | None = None) -> pd.DataFrame:
    manifest_path = Path(manifest)
    if not manifest_path.is_absolute():
        manifest_path = PROJECT_ROOT / manifest_path
    df = pd.read_csv(manifest_path)
    required = {"npy_path", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")
    if not df["split"].astype(str).str.lower().eq("train").all():
        raise ValueError("VTLP accepts training-only manifests; found non-train rows")
    if "patient_id" not in df.columns:
        raise ValueError("Manifest must contain patient_id for provenance/leakage auditing")
    if limit is not None:
        df = df.head(limit).copy()

    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    audio_cfg = cfg["audio"]
    vcfg = cfg["vtlp"]
    out_dir = PROJECT_ROOT / "data" / "augmented" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for idx, (_, row) in enumerate(df.iterrows()):
        source_path = _resolve_audio_path(row)
        x = np.load(source_path).astype(np.float32)
        expected = int(audio_cfg["target_sr"] * audio_cfg["duration_sec"])
        if x.ndim != 1 or len(x) != expected:
            raise ValueError(f"{source_path}: expected mono shape ({expected},), got {x.shape}")
        aug, params = vtlp_augment(
            x, sr=int(audio_cfg["target_sr"]),
            alpha_range=tuple(vcfg["alpha_range"]),
            f_hi=float(vcfg["f_hi_hz"]),
            gain_range=tuple(vcfg["gain_range"]),
            noise_std=float(vcfg["noise_std"]),
            n_fft=int(vcfg["n_fft"]), hop_length=int(vcfg["hop_length"]),
            seed=(int(seed) + idx if seed is not None else None),
        )
        sample_id = str(row.get("sample_id", f"sample_{idx}"))
        out_name = f"{sample_id}_vtlp_{idx:06d}.npy"
        out_path = out_dir / out_name
        np.save(out_path, aug.astype(audio_cfg.get("dtype", "float32")))

        new = row.to_dict()
        new["sample_id"] = out_name[:-4]
        new["npy_path"] = out_path.relative_to(PROJECT_ROOT).as_posix()
        new["data_root"] = "."
        new["augmented"] = True
        new["parent_sample_id"] = sample_id
        new["aug_ops"] = "vtlp"
        new["aug_vtlp_alpha"] = params["alpha"]
        new["aug_gain"] = params["gain"]
        new["aug_noise_std"] = params["noise_std"]
        new["aug_f_hi_hz"] = params["f_hi"]
        new["split"] = "train"
        rows.append(new)

    out_manifest = out_dir / "manifest_train_vtlp.csv"
    pd.DataFrame(rows).to_csv(out_manifest, index=False)
    print(f"Generated {len(rows)} VTLP samples -> {out_dir}")
    print(f"Manifest: {out_manifest.relative_to(PROJECT_ROOT)}")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Generate training-only VTLP audio copies")
    ap.add_argument("--manifest", required=True, help="training manifest CSV")
    ap.add_argument("--name", required=True, help="output experiment name")
    ap.add_argument("--config", default="configs/vtlp.yaml")
    ap.add_argument("--limit", type=int, default=None, help="small smoke run")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate(args.manifest, args.name, args.config, args.limit, args.seed)


if __name__ == "__main__":
    main()
