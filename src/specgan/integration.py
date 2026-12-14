"""Optional merge of real training cycles with GAN-generated cycles (training only).

    python -m src.specgan.integration --out data/merged/manifest_gan_train_real_only.csv      # real only
    python -m src.specgan.integration --synthetic-dir <dir> [<dir> ...] --out <merged.csv>    # + validated
    python -m src.specgan.integration --config configs/specgan_sprsound.yaml --set data.task=1-2 \
        --out data/merged/sprsound_task1-2_real_only.csv                                      # SPRSound

DEFAULT = SAFE: only synthetic rows with quality_status == "validated" are merged; rows that are
unvalidated (or come from a manifest without that column, e.g. the waveform GAN) are dropped
and counted. ``--include-unvalidated`` exists only for pipeline testing and must not be used
for model training. With no --synthetic-dir the output is the real strict-train manifest with
the extra columns, so downstream code can use one loader with or without synthetic data.

For downstream members (Member 3 onward). Works for ICBHI (default config) and SPRSound
(--config configs/specgan_sprsound.yaml, explicit data.task). Real rows come from the strict GAN-train split,
i.e. the patient-disjoint training partition; validation and official-test patients are
never included. Synthetic rows come from manifest_train_synthetic.csv files written by
src.specgan.generate (or src.gan.generate). The merged manifest:
  * keeps every real column; adds ``synthetic`` (False for real rows), the provenance columns
    (null for real rows) and ``data_root`` (project-relative folder that ``npy_path`` is
    relative to), so one loader can read both kinds of rows:
        wave = np.load(PROJECT_ROOT / row.data_root / row.npy_path)
  * refuses synthetic rows with a patient_id, a split other than train, duplicate sample_ids,
    or a label outside the configured classes;
  * refuses real rows from validation or official-test patients.
Synthetic data is optional: downstream code that ignores this file sees no change.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ..gan.synthetic import PROVENANCE_COLUMNS, validate_synthetic_manifest
from ..gan.utils import project_path


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(project_path(".").resolve()).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


def merge_training_manifest(real: pd.DataFrame, real_root: Path, synthetic_dirs: list[Path],
                            classes: list[str], forbidden_patients: set[str],
                            max_synthetic_per_class: dict[str, int] | None = None,
                            include_unvalidated: bool = False) -> pd.DataFrame:
    if real["patient_id"].astype(str).isin(forbidden_patients).any():
        raise ValueError("real rows include validation/test patients; refusing to merge")
    if set(real["split"]) != {"train"}:
        raise ValueError("real rows must come from the training partition")
    real = real.copy()
    real["synthetic"] = False
    for c in PROVENANCE_COLUMNS:
        if c != "synthetic":
            real[c] = None
    real["data_root"] = _rel(real_root)
    real["quality_status"] = "real"
    parts, excluded = [real], 0
    for d in synthetic_dirs:
        s = pd.read_csv(Path(d) / "manifest_train_synthetic.csv")
        validate_synthetic_manifest(s)
        if not set(s["label_name"]) <= set(classes):
            raise ValueError(f"{d}: unknown labels {set(s['label_name']) - set(classes)}")
        if not (s["label_id"] == s["label_name"].map({c: i for i, c in enumerate(classes)})).all():
            raise ValueError(f"{d}: label_id does not match the class order {classes}")
        s["data_root"] = _rel(Path(d))
        if "quality_status" not in s.columns:
            s["quality_status"] = "unvalidated"
        ok = s["quality_status"].eq("validated")
        excluded += int((~ok).sum())
        if not include_unvalidated:
            s = s[ok]
        parts.append(s)
    out = pd.concat(parts, ignore_index=True)
    syn = out["synthetic"].astype(bool)
    if max_synthetic_per_class:
        keep = pd.Series(True, index=out.index)
        for c, n in max_synthetic_per_class.items():
            idx = out.index[syn & out["label_name"].eq(c)]
            keep[idx[n:]] = False
        out = out[keep].reset_index(drop=True)
        syn = out["synthetic"].astype(bool)
    if not out["sample_id"].is_unique:
        raise ValueError("duplicate sample_id after merge")
    if out.loc[syn, "patient_id"].notna().any():
        raise ValueError("synthetic rows must have null patient_id")
    out.attrs["n_unvalidated_seen"] = excluded
    out.attrs["include_unvalidated"] = include_unvalidated
    return out


def summary(df: pd.DataFrame) -> dict:
    syn = df["synthetic"].astype(bool)
    return {"n_rows": len(df), "n_real": int((~syn).sum()), "n_synthetic": int(syn.sum()),
            "n_unvalidated_synthetic_seen": df.attrs.get("n_unvalidated_seen", 0),
            "unvalidated_included": df.attrs.get("include_unvalidated", False),
            "real_per_class": df[~syn]["label_name"].value_counts().to_dict(),
            "synthetic_per_class": df[syn]["label_name"].value_counts().to_dict()}


def main() -> None:
    from ..gan.splits import load_split
    from .protocols import official_test_patients
    from .train import load_config
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None,
                    help="default configs/specgan_icbhi.yaml; configs/specgan_sprsound.yaml "
                         "needs --set data.task=<1-1|1-2|2-1|2-2>")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--synthetic-dir", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-unvalidated", action="store_true",
                    help="pipeline testing only; never for model training")
    a = ap.parse_args()
    cfg = load_config(a.config, [*a.set, "data.protocol=strict"])
    d = cfg["data"]
    gan_train, val, _ = load_split(cfg)
    test_p = official_test_patients(cfg)
    if not test_p:
        raise RuntimeError("no official test patient IDs found; cannot verify leakage")
    forbidden = set(val["patient_id"].astype(str)) | {str(p) for p in test_p}
    out = merge_training_manifest(gan_train, project_path(d["processed_root"]),
                                  [Path(x) for x in a.synthetic_dir], list(d["classes"]), forbidden,
                                  include_unvalidated=a.include_unvalidated)
    dst = project_path(a.out)
    if dst.exists():
        raise FileExistsError(f"{dst} exists; refusing to overwrite")
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    print(json.dumps(summary(out), indent=1)); print("written:", dst.as_posix())


if __name__ == "__main__":
    main()
