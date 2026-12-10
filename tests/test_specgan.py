"""Tests for the spectrogram representation and Griffin-Lim reconstruction (src.specgan)."""
import math

import numpy as np
import pytest
import torch

from src.specgan.spectral import (GAN_BINS, GAN_FRAMES, SpecConfig, from_gan_tensor, from_logspec,
                                  griffin_lim, istft, reconstruct, stft, to_gan_tensor, to_logspec)

CFG = SpecConfig(n_fft=512, hop=128, length=16000)


def _signal(n=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(CFG.length) / CFG.sr
    x = 0.3 * torch.sin(2 * math.pi * 400 * t) + 0.1 * torch.randn(n, CFG.length, generator=g)
    x[:, ::2000] += 0.8                                    # crackle-like clicks
    return x / x.abs().amax(-1, keepdim=True)


def test_log_transform_bounded_and_invertible():
    x = _signal()
    mag = stft(x, CFG).abs()
    s = to_logspec(mag, CFG)
    assert s.min() >= -1 and s.max() <= 1                  # fixed, data-independent scaling
    back = from_logspec(s, CFG)
    above = mag > CFG.floor
    assert torch.allclose(back[above], mag[above], rtol=1e-4)
    assert torch.allclose(back[~above], torch.full_like(back[~above], CFG.floor), rtol=1e-4)


def test_true_phase_round_trip_is_near_lossless():
    x = _signal()
    X = stft(x, CFG)
    mag = from_logspec(to_logspec(X.abs(), CFG), CFG)
    y = istft(mag * torch.polar(torch.ones_like(mag), X.angle()), CFG)
    snr = 10 * torch.log10((x ** 2).sum() / ((x - y) ** 2).sum())
    assert snr > 80


def test_reconstruction_matches_member1_format_and_is_deterministic():
    x = _signal()
    s = to_logspec(stft(x, CFG).abs(), CFG)
    a, b = reconstruct(s, CFG, n_iter=8, seed=3), reconstruct(s, CFG, n_iter=8, seed=3)
    assert a.shape == (2, CFG.length) and a.dtype == torch.float32
    assert torch.isfinite(a).all() and torch.allclose(a.abs().amax(-1), torch.ones(2))
    assert torch.equal(a, b)


def test_griffin_lim_improves_with_iterations():
    x = _signal(1)
    mag = stft(x, CFG).abs()
    err = [((stft(griffin_lim(mag, CFG, n), CFG).abs() - mag).norm() / mag.norm()).item()
           for n in (1, 32)]
    assert err[1] < err[0]


def test_gan_tensor_shape_and_inverse():
    cfg = SpecConfig(512, 128)                             # full 128000-sample clip
    s = torch.rand(2, cfg.n_bins, cfg.n_frames) * 2 - 1
    g = to_gan_tensor(s)
    assert g.shape == (2, 1, GAN_BINS, GAN_FRAMES) == (2, 1, 256, 1000)
    back = from_gan_tensor(g, cfg)
    assert back.shape == s.shape
    assert torch.equal(back[:, :GAN_BINS, :GAN_FRAMES], s[:, :GAN_BINS, :GAN_FRAMES])
    assert (back[:, GAN_BINS:] == -1).all() and torch.equal(back[:, :, -1], back[:, :, -2])


def test_spec_config_describes_resolution():
    d = SpecConfig(512, 128).describe()
    assert d["window_ms"] == 32 and d["hop_ms"] == 8 and d["bin_hz"] == 31.25
    assert d["shape"] == [257, 1001]
