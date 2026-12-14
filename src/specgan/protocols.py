"""Dataset dispatch for splits and leakage guards (ICBHI and SPRSound).

ICBHI behaviour is unchanged (src.gan.splits); SPRSound lives in src.specgan.sprsound.

    python -m src.specgan.protocols --config configs/specgan_icbhi.yaml --protocol strict
    python -m src.specgan.protocols --config configs/specgan_sprsound.yaml --set data.task=1-2
"""
from __future__ import annotations

import argparse

from ..gan.utils import project_path


def dataset_of(cfg: dict) -> str:
    ds = cfg["data"].get("dataset", "icbhi")
    if ds not in ("icbhi", "sprsound"):
        raise ValueError(f"Unsupported dataset {ds!r}")
    return ds


def build_splits(cfg: dict, protocol: str | None = None, write: bool = True) -> dict:
    if dataset_of(cfg) == "sprsound":
        from .sprsound import build_splits as b
    else:
        from ..gan.splits import build_splits as b
    return b(cfg, protocol, write)


def official_test_patients(cfg: dict) -> set[str]:
    """Patient IDs of the dataset's official test partition(s) (IDs only)."""
    from ..config import load_config as load_preprocess_config
    d = cfg["data"]
    pcfg = load_preprocess_config(project_path(d["preprocess_config"]))
    if dataset_of(cfg) == "sprsound":
        from .sprsound import test_patients
        ids, _ = test_patients(project_path(d["processed_root"]),
                               project_path(pcfg["paths"]["sprsound_dir"]), pcfg)
        return ids
    from ..gan.splits import official_partition_patients
    return official_partition_patients(project_path(pcfg["paths"]["icbhi_dir"]),
                                       pcfg["icbhi"]["split_file_name"])["test"]


def main() -> None:
    from ..gan.splits import _print_summary
    from .train import load_config
    ap = argparse.ArgumentParser(description="Build GAN-train/val splits (training data only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--protocol", choices=["strict", "official"], default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    _print_summary(build_splits(load_config(a.config, a.set), a.protocol))


if __name__ == "__main__":
    main()
