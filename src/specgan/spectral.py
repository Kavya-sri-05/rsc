"""Reversible linear-frequency log-magnitude STFT representation and Griffin-Lim inversion.

Representation (per clip, Member 1 format: 16 kHz, 128000 samples, peak-normalised float32):
    X     = STFT(x; n_fft, hop, periodic Hann, centre=True)
    S     = log(max(|X|, floor))
    S_n   = 2 * (S - log floor) / (log(n_fft / 2) - log floor) - 1      in [-1, 1]

``n_fft / 2`` (the Hann window sum) bounds |X| for a peak-normalised signal (|x| <= 1), so
the scaling is fixed and data-independent and the map is exactly invertible above the floor.
The only information lost is (a) magnitudes below the floor and (b) the phase, which is
re-estimated with fast Griffin-Lim (Perraudin et al., 2013; momentum 0.99).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class SpecConfig:
    n_fft: int = 512
    hop: int = 128
    floor: float = 1e-5
    sr: int = 16000
    length: int = 128000

    @property
    def log_max(self) -> float:
        return math.log(self.n_fft / 2)

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def n_frames(self) -> int:
        return self.length // self.hop + 1

    def describe(self) -> dict:
        return asdict(self) | {"window_ms": 1000 * self.n_fft / self.sr,
                               "hop_ms": 1000 * self.hop / self.sr,
                               "bin_hz": self.sr / self.n_fft,
                               "shape": [self.n_bins, self.n_frames]}


def _window(cfg: SpecConfig, device) -> torch.Tensor:
    return torch.hann_window(cfg.n_fft, periodic=True, device=device)


def stft(x: torch.Tensor, cfg: SpecConfig) -> torch.Tensor:
    """(B, L) real -> (B, F, T) complex."""
    return torch.stft(x, cfg.n_fft, cfg.hop, window=_window(cfg, x.device), center=True,
                      pad_mode="reflect", return_complex=True)


def istft(X: torch.Tensor, cfg: SpecConfig) -> torch.Tensor:
    return torch.istft(X, cfg.n_fft, cfg.hop, window=_window(cfg, X.device), center=True,
                       length=cfg.length)


def to_logspec(mag: torch.Tensor, cfg: SpecConfig) -> torch.Tensor:
    lf = math.log(cfg.floor)
    return 2 * (torch.log(mag.clamp_min(cfg.floor)) - lf) / (cfg.log_max - lf) - 1


def from_logspec(s: torch.Tensor, cfg: SpecConfig) -> torch.Tensor:
    lf = math.log(cfg.floor)
    return torch.exp((s.clamp(-1, 1) + 1) / 2 * (cfg.log_max - lf) + lf)


def griffin_lim(mag: torch.Tensor, cfg: SpecConfig, n_iter: int = 100, momentum: float = 0.99,
                seed: int = 0) -> torch.Tensor:
    """Fast Griffin-Lim: (B, F, T) magnitude -> (B, L) waveform, deterministic for a seed."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    phase = torch.rand(mag.shape, generator=g).to(mag.device) * 2 * math.pi
    angles = torch.polar(torch.ones_like(mag), phase)
    prev = torch.zeros_like(angles)
    for _ in range(n_iter):
        rebuilt = stft(istft(mag * angles, cfg), cfg)
        accel = rebuilt - (momentum / (1 + momentum)) * prev
        angles = accel / accel.abs().clamp_min(1e-16)
        prev = rebuilt
    return istft(mag * angles, cfg)


def peak_normalise(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Member 1 convention (audio_utils.normalize_amplitude, method='peak')."""
    return x / x.abs().amax(dim=-1, keepdim=True).clamp_min(eps)


def reconstruct(logspec: torch.Tensor, cfg: SpecConfig, n_iter: int = 100,
                seed: int = 0) -> torch.Tensor:
    """Normalised log-spectrogram (B, F, T) -> peak-normalised float32 waveform (B, length)."""
    return peak_normalise(griffin_lim(from_logspec(logspec, cfg), cfg, n_iter, seed=seed)).float()


# ----------------------------------------------------------------------------- GAN tensor
# Conversion between the STFT grid and the GAN tensor (n_fft 512, hop 128, 128000 samples):
#   STFT log-spectrogram  (B, 257, 1001): bins 0..256 = 0..8000 Hz (31.25 Hz apart),
#                                         frames 0..1000 = 0..8 s (8 ms apart, centred)
#   GAN tensor            (B, 1, 256, 1000): bins 0..255 (0..7969 Hz), frames 0..999
#   restoration           Nyquist bin (8000 Hz) set to the log floor (-1, i.e. |X| = 1e-5);
#                         frame 1000 (the final centred frame, half reflect-padding) = copy of 999.
# Both dropped slices carry negligible information (checked in tensor_check: log-mel MAE 0.53 dB
# vs 0.57 dB for the full spectrogram). The general rule is (n_fft/2, length/hop).
GAN_BINS, GAN_FRAMES = 256, 1000


def gan_shape(cfg: SpecConfig) -> tuple[int, int]:
    return cfg.n_fft // 2, cfg.length // cfg.hop


def to_gan_tensor(logspec: torch.Tensor, cfg: SpecConfig | None = None) -> torch.Tensor:
    """(B, F+1, T+1) normalised log-spectrogram -> (B, 1, F, T) GAN tensor.
    Drops only the Nyquist bin and the last frame. A 0-4 kHz crop was rejected: although real
    cycles carry ~0.001% (median) of their energy above 4 kHz, zeroing that band changed
    log-mel features by ~11 dB (a trivial real/synthetic cue for downstream Mel/MFCC/CQT)."""
    f, t = gan_shape(cfg) if cfg is not None else (GAN_BINS, GAN_FRAMES)
    if logspec.shape[-2:] != (f + 1, t + 1):
        raise ValueError(f"expected (..., {f + 1}, {t + 1}) spectrogram, got {tuple(logspec.shape)}")
    return logspec[:, :f, :t].unsqueeze(1)


def from_gan_tensor(t: torch.Tensor, cfg: SpecConfig) -> torch.Tensor:
    """Inverse of to_gan_tensor: (B, 1, F, T) -> (B, F+1, T+1); Nyquist bin = floor (-1),
    last frame = copy of the previous one."""
    f, n = gan_shape(cfg)
    if t.shape[1:] != (1, f, n):
        raise ValueError(f"expected (B, 1, {f}, {n}) GAN tensor, got {tuple(t.shape)}")
    s = t.squeeze(1)
    s = torch.cat([s, s[:, :, -1:]], dim=2)
    pad = -torch.ones(s.shape[0], 1, s.shape[2], device=s.device, dtype=s.dtype)
    return torch.cat([s, pad], dim=1)


def waveform_to_gan(x: torch.Tensor, cfg: SpecConfig) -> torch.Tensor:
    """(B, L) peak-normalised waveform -> (B, 1, F, T) GAN tensor in [-1, 1]."""
    return to_gan_tensor(to_logspec(stft(x, cfg).abs(), cfg), cfg)


def gan_to_waveform(t: torch.Tensor, cfg: SpecConfig, n_iter: int = 100, seed: int = 0) -> torch.Tensor:
    """(B, 1, F, T) GAN tensor -> (B, L) peak-normalised float32 waveform (Griffin-Lim)."""
    return reconstruct(from_gan_tensor(t, cfg), cfg, n_iter=n_iter, seed=seed)
