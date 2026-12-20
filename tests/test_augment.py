"""Tests for waveform augmentation (Module 1 Part 3). No dataset or torch needed."""
import numpy as np
import pandas as pd
import pytest

from src.audio_utils import fix_length
from src.augment.generate import generate
from src.augment.waveform import (OPS, WaveformAugmenter, _band_power, add_noise, sample_rng,
                                  time_shift, time_stretch)
from src.config import PROJECT_ROOT, load_config

SR, N = 16000, 128000


@pytest.fixture
def cfg():
    return load_config(PROJECT_ROOT / "configs" / "augment.yaml")


def breath(seconds=2.5, freq=400.0):
    """One 'wheeze' cycle, circularly padded and peak-normalised like Member 1's output."""
    t = np.arange(int(seconds * SR)) / SR
    y = (np.sin(2 * np.pi * freq * t) * np.hanning(len(t))).astype(np.float32)
    x = fix_length(y, N)[0]
    return x / np.abs(x).max()


# ---------- operations
def test_shift_keeps_every_sample():
    y = np.arange(10)
    assert np.array_equal(time_shift(y, 3), [7, 8, 9, 0, 1, 2, 3, 4, 5, 6])
    assert np.array_equal(time_shift(time_shift(y, 3), -3), y)


@pytest.mark.parametrize("rate", [0.9, 1.0, 1.1])
def test_stretch_changes_duration_not_pitch(rate):
    y = np.sin(2 * np.pi * 400 * np.arange(2 * SR) / SR).astype(np.float32)
    z = time_stretch(y, rate)
    assert len(z) == round(len(y) / rate)
    peak = np.argmax(np.abs(np.fft.rfft(z))) * SR / len(z)
    assert abs(peak - 400) < 5


def test_stretch_keeps_clicks_sharp():
    y = np.random.default_rng(0).normal(0, 0.01, SR).astype(np.float32)
    y[4000::4000] += 1.0                                      # crackle-like clicks
    for rate in (0.9, 1.1):
        assert np.abs(time_stretch(y, rate)).max() > 0.7


def test_stretch_handles_very_short_segments():
    assert len(time_stretch(np.ones(800, np.float32), 1.1)) == round(800 / 1.1)


@pytest.mark.parametrize("snr", [10.0, 25.0])
def test_noise_has_requested_snr_and_bandwidth(snr):
    x, band = breath(), (100, 2000)
    noise = np.random.default_rng(0).standard_normal(N)
    added = add_noise(x, noise, snr, SR, band, 4000).astype(np.float64) - x
    got = 10 * np.log10(_band_power(x, SR, band) / _band_power(added, SR, band))
    assert abs(got - snr) < 0.1
    assert _band_power(added, SR, (4100, 8000)) < 1e-6 * _band_power(added, SR, (0, 4000))


# ---------- combined augmenter
@pytest.mark.parametrize("ops", [("noise",), ("shift",), ("stretch",), OPS])
@pytest.mark.parametrize("seconds", [0.126, 2.5, 7.9, 8.0])
def test_output_contract(cfg, ops, seconds):
    x = breath(seconds)
    before = x.copy()
    for c in range(5):
        y, info = WaveformAugmenter(cfg, ops)(x, seconds, sample_rng(1, "a", c))
        assert y.shape == (N,) and y.dtype == np.float32 and np.isfinite(y).all()
        assert np.isclose(np.abs(y).max(), 1.0)
        assert not np.array_equal(y, x)
        assert set(info["aug_ops"].split("+")) <= set(ops)
        assert info["orig_duration_sec"] <= 8.0               # nothing was cut off
    assert np.array_equal(x, before)                          # input is not modified


def test_stretch_keeps_first_and_last_samples():
    y = np.random.default_rng(1).normal(0, 0.3, 30000).astype(np.float32)
    for rate in (0.9, 1.1):
        z = time_stretch(y, rate)
        assert np.isclose(z[0], y[0], atol=1e-6) and np.isclose(z[-1], y[-1], atol=1e-6)


def test_noise_respects_original_sample_rate(cfg):
    from src.augment.waveform import _band_power
    x = breath()
    for c in range(8):
        y, info = WaveformAugmenter(cfg, ("noise",))(x, 2.5, sample_rng(0, "a", c), "icbhi", 4000)
        assert info["aug_noise_max_hz"] == 2000
        assert _band_power(y, SR, (2100, 8000)) < 1e-6 * _band_power(y, SR, (0, 2000))


def test_source_sample_rates(tmp_path):
    import soundfile as sf
    from src.augment.waveform import source_sample_rates
    (tmp_path / "sub").mkdir()
    sf.write(tmp_path / "sub" / "a.wav", np.zeros(400), 4000)
    sf.write(tmp_path / "b.wav", np.zeros(4410), 44100)
    assert source_sample_rates([tmp_path, tmp_path / "missing"]) == {"a.wav": 4000, "b.wav": 44100}


def test_stretched_breath_still_repeats_cleanly(cfg):
    y, info = WaveformAugmenter(cfg, ("stretch",))(breath(2.5), 2.5, sample_rng(0, "a", 0))
    n = round(info["orig_duration_sec"] * SR)
    assert np.allclose(y[:n], y[n:2 * n])


def test_same_seed_same_result(cfg):
    aug, x = WaveformAugmenter(cfg), breath()
    a, b, c = (aug(x, 2.5, sample_rng(42, "clip", k))[0] for k in (0, 0, 1))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_environmental_noise_folder(cfg, tmp_path):
    import soundfile as sf
    cfg["noise"]["env_dir"] = str(tmp_path)
    with pytest.raises(FileNotFoundError):
        WaveformAugmenter(cfg, ("noise",))
    sf.write(tmp_path / "ward.wav", np.random.default_rng(0).normal(0, 0.1, SR), SR)
    aug = WaveformAugmenter(cfg, ("noise",))
    for c in range(6):
        assert np.isfinite(aug(breath(), 2.5, sample_rng(0, "a", c))[0]).all()


# ---------- generator + manifest
@pytest.fixture
def real(tmp_path):
    root = tmp_path / "processed"
    root.mkdir()
    rows = []
    for i, label in enumerate(["Normal", "Crackle", "Wheeze", "Both"]):
        np.save(root / f"s{i}.npy", breath(2.0 + i))
        rows.append({"sample_id": f"s{i}", "npy_path": f"s{i}.npy", "dataset": "icbhi",
                     "split": "train", "orig_duration_sec": 2.0 + i, "padded": True,
                     "silent": False, "label_id": i, "label_name": label, "patient_id": 100 + i})
    return pd.DataFrame(rows), root


def test_generate_manifest(cfg, real, tmp_path):
    df, root = real
    out = generate(df, cfg, tmp_path / "aug", copies=2, data_root=str(root))
    m = pd.read_csv(tmp_path / "aug" / "manifest_train_augmented.csv")
    assert len(out) == len(m) == 8 and m["sample_id"].is_unique
    assert set(m["split"]) == {"train"} and m["augmented"].all()
    parents = df.set_index("sample_id").loc[m["parent_sample_id"]]
    for col in ("label_id", "label_name", "patient_id"):      # inherited from the parent
        assert (parents[col].to_numpy() == m[col].to_numpy()).all()
    for r in m.itertuples():
        assert np.load(PROJECT_ROOT / r.data_root / r.npy_path).shape == (N,)
    with pytest.raises(FileExistsError):
        generate(df, cfg, tmp_path / "aug", data_root=str(root))


def test_generate_refuses_test_rows(cfg, real, tmp_path):
    df, root = real
    df.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="training-only"):
        generate(df, cfg, tmp_path / "aug", data_root=str(root))
