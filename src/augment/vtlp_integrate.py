
"""Merge real SPRSound training rows with their VTLP copies.

Validation and official test manifests are never modified.
VTLP copies retain patient IDs and parent sample IDs for provenance.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT


def merge(real_manifest: str, vtlp_manifest: str, output: str) -> dict:
    def resolve(path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    real_path = resolve(real_manifest)
    vtlp_path = resolve(vtlp_manifest)
    output_path = resolve(output)

    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_path}")

    real = pd.read_csv(real_path)
    aug = pd.read_csv(vtlp_path)

    required = {
        "sample_id", "npy_path", "split", "patient_id",
        "label_id", "label_name"
    }

    for name, df in (("real", real), ("VTLP", aug)):
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name} manifest missing columns: {sorted(missing)}")
        if not df["split"].astype(str).str.lower().eq("train").all():
            raise ValueError(f"{name} manifest contains non-training rows")

    if not aug["augmented"].astype(bool).all():
        raise ValueError("VTLP manifest contains rows not marked augmented")
    if not aug["aug_ops"].astype(str).eq("vtlp").all():
        raise ValueError("Unexpected augmentation operation")
    if aug["patient_id"].isna().any():
        raise ValueError("VTLP patient IDs must be preserved")
    if not aug["parent_sample_id"].astype(str).isin(
        real["sample_id"].astype(str)
    ).all():
        raise ValueError("VTLP parent sample IDs do not match real training rows")

    # The two manifests must represent the same task and label mapping.
    if set(real["label_name"].dropna()) != set(aug["label_name"].dropna()):
        raise ValueError("Real and VTLP label vocabularies differ")

    if not real["sample_id"].is_unique or not aug["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs found")

    real = real.copy()
    aug = aug.copy()

    real["synthetic"] = False
    real["augmentation_type"] = "real"
    aug["synthetic"] = False
    aug["augmentation_type"] = "vtlp"

    # Use explicit project-relative data roots for both source types.
    real["data_root"] = "data/processed_recovered"
    aug["data_root"] = "."

    combined = pd.concat([real, aug], ignore_index=True)

    if not combined["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs after merge")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)

    result = {
        "real_rows": len(real),
        "vtlp_rows": len(aug),
        "total_rows": len(combined),
        "all_train_only": bool(combined["split"].eq("train").all()),
        "unique_sample_ids": bool(combined["sample_id"].is_unique),
        "labels": combined["label_name"].value_counts().to_dict(),
        "output": output_path.as_posix(),
    }
    print(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge real SPRSound training data with VTLP copies"
    )
    parser.add_argument("--real", required=True)
    parser.add_argument("--vtlp", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    merge(args.real, args.vtlp, args.out)


if __name__ == "__main__":
    main()
