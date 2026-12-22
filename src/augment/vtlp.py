"""VTLP-Patch-style frequency-warp augmentation for respiratory audio.

This is a reproducible STFT-domain implementation inspired by Section 2.2,
Equations (1)-(2) of Dong et al. (2025). The paper specifies F_hi=2000 Hz,
random alpha, gain lambda and additive Gaussian noise, but does not publish
numeric ranges for alpha/lambda/noise in the article. Those ranges are
therefore explicit configurable implementation choices, not paper values.
"""
from __future__ import annotations

import numpy as np
import librosa


def _frequency_map(freqs: np.ndarray, sr: int, alpha: float, f_hi: float) -> np.ndarray:
    """Map output frequencies to source frequencies using a piecewise-linear VTLP map.

    The forward map has slope alpha below a pivot and is linear to Nyquist
    above it. We invert that monotonic map numerically to resample the
    magnitude/complex STFT along the frequency axis.
    """
    nyquist = sr / 2.0
    pivot = min(float(f_hi), nyquist * 0.95)
    if not (0.0 < alpha and 0.0 < pivot < nyquist):
        raise ValueError("alpha must be > 0 and f_hi must lie below Nyquist")

    # Forward map: f_warp = alpha*f below pivot; linear segment joins
    # (pivot, alpha*pivot) to (Nyquist, Nyquist).
    mapped_pivot = alpha * pivot
    if mapped_pivot >= nyquist:
        mapped_pivot = nyquist * 0.999
    warped = np.where(
        freqs <= pivot,
        alpha * freqs,
        mapped_pivot + (nyquist - mapped_pivot) *
        (freqs - pivot) / (nyquist - pivot),
    )
    # Invert by interpolation: for each target bin, find its source bin.
    source_freqs = np.interp(freqs, warped, freqs)
    return source_freqs


def vtlp_augment(
    audio: np.ndarray,
    sr: int = 16000,
    *,
    alpha: float | None = None,
    alpha_range: tuple[float, float] = (0.90, 1.10),
    f_hi: float = 2000.0,
    gain: float | None = None,
    gain_range: tuple[float, float] = (0.90, 1.10),
    noise_std: float = 0.001,
    seed: int | None = None,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> tuple[np.ndarray, dict]:
    """Return one augmented waveform and the sampled augmentation parameters.

    Input duration/shape is preserved. The input is expected to be mono
    floating-point audio already resampled and length-fixed by Module 1.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError(f"Expected mono 1-D audio, got shape {x.shape}")
    if x.size == 0:
        raise ValueError("Cannot augment empty audio")
    if not np.isfinite(x).all():
        raise ValueError("Audio contains NaN or infinity")
    if sr <= 0 or n_fft < 2 or hop_length < 1:
        raise ValueError("Invalid sr/n_fft/hop_length")

    rng = np.random.default_rng(seed)
    if alpha is None:
        alpha = float(rng.uniform(*alpha_range))
    if gain is None:
        gain = float(rng.uniform(*gain_range))
    if not (alpha_range[0] <= alpha <= alpha_range[1]):
        raise ValueError("alpha is outside alpha_range")
    if not (gain_range[0] <= gain <= gain_range[1]):
        raise ValueError("gain is outside gain_range")
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")

    stft = librosa.stft(x, n_fft=n_fft, hop_length=hop_length, window="hann")
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    src_freqs = _frequency_map(freqs, sr, alpha, f_hi)
    bin_positions = src_freqs / (sr / n_fft)

    # Interpolate real and imaginary parts independently to preserve phase.
    warped = np.empty_like(stft)
    bins = np.arange(stft.shape[0], dtype=np.float32)
    for frame in range(stft.shape[1]):
        warped[:, frame] = (
            np.interp(bin_positions, bins, stft[:, frame].real)
            + 1j * np.interp(bin_positions, bins, stft[:, frame].imag)
        )

    y = librosa.istft(
        warped, hop_length=hop_length, window="hann", length=len(x)
    ).astype(np.float32)
    y *= np.float32(gain)
    if noise_std:
        # Noise scale is relative to the input RMS, avoiding a fixed
        # absolute noise level across recordings of different loudness.
        rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
        y += rng.normal(0.0, noise_std * max(rms, 1e-8), size=y.shape).astype(np.float32)

    # Preserve the gain perturbation where possible; only clip samples that
    # exceed the normalized waveform range instead of peak-renormalizing the
    # whole clip (which would cancel the gain augmentation).
    y = np.clip(y, -1.0, 1.0)
    y = np.ascontiguousarray(y, dtype=np.float32)
    if y.shape != x.shape or not np.isfinite(y).all():
        raise RuntimeError("VTLP produced invalid output")
    return y, {"alpha": float(alpha), "gain": float(gain),
               "noise_std": float(noise_std), "f_hi": float(f_hi)}
