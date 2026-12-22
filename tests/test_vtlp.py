import numpy as np
import pytest

from src.augment.vtlp import vtlp_augment


def test_vtlp_preserves_shape_and_finite_values():
    x = np.sin(2 * np.pi * 300 * np.arange(128000) / 16000).astype(np.float32)
    y, params = vtlp_augment(x, seed=7)
    assert y.shape == x.shape
    assert y.dtype == np.float32
    assert np.isfinite(y).all()
    assert np.max(np.abs(y)) <= 1.0 + 1e-6
    assert 0.90 <= params["alpha"] <= 1.10


def test_vtlp_is_reproducible_with_seed():
    x = np.random.default_rng(1).normal(0, 0.1, 4096).astype(np.float32)
    a, _ = vtlp_augment(x, seed=123)
    b, _ = vtlp_augment(x, seed=123)
    np.testing.assert_allclose(a, b, atol=1e-7)


def test_vtlp_rejects_bad_audio():
    with pytest.raises(ValueError):
        vtlp_augment(np.array([], dtype=np.float32))
    with pytest.raises(ValueError):
        vtlp_augment(np.zeros((2, 100), dtype=np.float32))
    with pytest.raises(ValueError):
        vtlp_augment(np.array([np.nan], dtype=np.float32))


def test_vtlp_identity_like_alpha_one_without_gain_noise():
    x = np.random.default_rng(2).normal(0, 0.05, 4096).astype(np.float32)
    y, _ = vtlp_augment(x, alpha=1.0, alpha_range=(0.9, 1.1),
                        gain=1.0, gain_range=(0.9, 1.1),
                        noise_std=0.0, seed=5)
    assert y.shape == x.shape
    assert np.isfinite(y).all()


def test_vtlp_changes_spectral_signal_for_non_identity_alpha():
    sr = 16000
    t = np.arange(16000, dtype=np.float32) / sr
    x = (0.5 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
    y, _ = vtlp_augment(x, sr=sr, alpha=1.08, gain=1.0,
                        noise_std=0.0, seed=4)
    assert y.shape == x.shape
    assert not np.allclose(y, x)
