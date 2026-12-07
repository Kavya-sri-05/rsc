"""Check that the dataset folders are filled correctly BEFORE preprocessing.

    python -m src.verify_data
"""
from __future__ import annotations

from .config import get_paths, load_config

# Expected file counts from the official releases (warnings only, not errors)
ICBHI_EXPECTED_WAV = 920
SPR_EXPECTED = {"train": 1949, "test2022": 734, "test2023": 871}


def main() -> None:
    cfg = load_config()
    paths = get_paths(cfg)

    print("== ICBHI ==")
    root = paths["icbhi"]
    wavs = list(root.rglob("*.wav")) if root.exists() else []
    txts = [p for p in root.rglob("*.txt")] if root.exists() else []
    split = list(root.rglob(cfg["icbhi"]["split_file_name"])) if root.exists() else []
    print(f"folder        : {root}")
    print(f"wav files     : {len(wavs)} (expected {ICBHI_EXPECTED_WAV})")
    print(f"txt files     : {len(txts)}")
    print(f"official split: {'FOUND' if split else 'MISSING (fallback split will be used)'}")

    print("\n== SPRSound ==")
    root = paths["sprsound"]
    for name, spec in cfg["sprsound"]["splits"].items():
        wd, jd = root / spec["wav_dir"], root / spec["json_dir"]
        nw = len(list(wd.rglob("*.wav"))) if wd.is_dir() else None
        nj = len(list(jd.rglob("*.json"))) if jd.is_dir() else None
        status = "OK" if nw and nw == nj else "CHECK"
        print(f"{name:9s} wav={nw} json={nj} (expected ~{SPR_EXPECTED.get(name)}) -> {status}")
        if nw is None:
            print(f"          missing folder: {wd}")


if __name__ == "__main__":
    main()
