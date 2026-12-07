"""Tests for the preprocessing pipeline, using real datasets with helper-level unit checks."""

import numpy as np
import pytest

from src.audio_utils import fix_length, normalize_amplitude
from src.config import get_paths, load_config
from src.preprocess import run_pipeline


def test_fix_length_circular_and_truncate():
    y = np.arange(5, dtype=np.float32)
    out, padded, trunc = fix_length(y, 12, "circular")
    assert len(out) == 12 and padded and not trunc
    assert np.array_equal(out[:7], np.array([0, 1, 2, 3, 4, 0, 1], dtype=np.float32))
    out, padded, trunc = fix_length(np.arange(20, dtype=np.float32), 8)
    assert len(out) == 8 and trunc and not padded


def test_normalize_peak_and_silence():
    y, silent = normalize_amplitude(np.array([0.1, -0.5, 0.25], dtype=np.float32))
    assert np.isclose(np.abs(y).max(), 1.0) and not silent
    y, silent = normalize_amplitude(np.zeros(10, dtype=np.float32))
    assert silent and not y.any()


def test_real_data_preprocessing(tmp_path):
    """Process a small sample from each real dataset into an isolated output folder."""
    cfg = load_config()
    raw_paths = get_paths(cfg)
    if not any(raw_paths["icbhi"].rglob("*.wav")):
        pytest.skip("Real ICBHI data is not installed")
    if not any(raw_paths["sprsound"].rglob("*.wav")):
        pytest.skip("Real SPRSound data is not installed")

    cfg["paths"]["processed_dir"] = str(tmp_path / "out")
    df = run_pipeline(cfg, "all", workers=1, limit=5)
    assert not df.empty
    assert {"icbhi", "sprsound"}.issubset(set(df["dataset"]))

    target_len = int(cfg["audio"]["duration_sec"] * cfg["audio"]["target_sr"])
    assert target_len == 128000

    out_root = tmp_path / "out"
    for relative_path in df["npy_path"]:
        x = np.load(out_root / relative_path)
        assert x.shape == (target_len,)
        assert np.isfinite(x).all()
        assert np.abs(x).max() <= 1.0 + 1e-6

    icbhi_cycle = df[df["dataset"].eq("icbhi") & df["level"].eq("cycle")]
    spr_event = df[df["dataset"].eq("sprsound") & df["level"].eq("event")]
    spr_record = df[df["dataset"].eq("sprsound") & df["level"].eq("record")]

    assert not icbhi_cycle.empty
    assert set(icbhi_cycle["label_name"]).issubset(
        {"Normal", "Crackle", "Wheeze", "Both"}
    )
    if not spr_event.empty:
        assert set(spr_event["label_name"]).issubset(
            {"Normal", "Rhonchi", "Wheeze", "Stridor",
             "Coarse Crackle", "Fine Crackle", "Wheeze+Crackle"}
        )
    assert not spr_record.empty
    assert set(spr_record["label_3class"]).issubset({0, 1, 2})
