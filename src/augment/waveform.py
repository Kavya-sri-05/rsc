"""Noise addition, time shifting and time stretching for one preprocessed 8 s clip.

Short cycles were circularly padded to 8 s by Member 1 (the same breath repeated). Stretch and
shift therefore work on the ORIGINAL breath only (the first ``orig_duration_sec`` seconds) and
the result is padded again with Member 1's ``fix_length``. Noise is added last, on the full
8 s, so it does not repeat with the breath. Finally the clip is peak-normalised again.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from ..audio_utils import fix_length, load_audio, normalize_amplitude

OPS = ("stretch", "shift", "noise")          # order of application


# ------------------------------------------------------------------ the three operations
def time_shift(y: np.ndarray, shift: int) -> np.ndarray:
    """Circular shift by ``shift`` samples: nothing is lost and no silence is inserted."""
    return np.roll(y, shift)


def time_stretch(y: np.ndarray, rate: float, frame: int = 512, search: int = 128) -> np.ndarray:
    """Change duration to len(y) / rate without changing pitch (WSOLA).

    Copies short windowed pieces of the waveform and overlaps them where they match best.
    Chosen over librosa's phase vocoder, which smears crackles (see docs/module1_part3).
    """
    if rate <= 0:
        raise ValueError("rate must be > 0")
    hop, win = frame // 2, np.hanning(frame + 1)[:-1]
    n_out = int(round(len(y) / rate))
    src = np.pad(y.astype(np.float64), (hop, frame + hop + 2 * search))
    out = np.zeros(n_out + 2 * frame)
    out[:frame] += src[:frame] * win
    prev = 0
    for k in range(1, (n_out + hop) // hop + 1):
        target = src[prev + hop:prev + hop + frame]           # natural continuation
        lo = max(int(round(k * hop * rate)) - search, 0)
        region = src[lo:lo + 2 * search + frame]
        if len(target) < frame or len(region) < frame:
            break
        energy = np.sqrt(np.convolve(region ** 2, np.ones(frame), "valid"))
        score = np.correlate(region, target, "valid") / (energy + 1e-9)
        prev = lo + int(np.argmax(score))                     # best matching piece
        out[k * hop:k * hop + frame] += src[prev:prev + frame] * win
    out = out[hop:hop + n_out]
    # End on the input's own last samples (it already starts on its first ones), so the joins
    # created by circular padding are exactly as smooth or as abrupt as in Member 1's clips.
    n = min(frame, len(out), len(y))
    fade = np.linspace(0.0, 1.0, n)
    out[-n:] = out[-n:] * (1 - fade) + y[-n:] * fade
    return out.astype(np.float32)


def _band_power(y: np.ndarray, sr: int, band: tuple[float, float]) -> float:
    p = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    return float(p[(f >= band[0]) & (f <= band[1])].sum())


def add_noise(y: np.ndarray, noise: np.ndarray, snr_db: float, sr: int,
              snr_band_hz: tuple[float, float], max_freq_hz: float) -> np.ndarray:
    """Add ``noise`` (low-passed at max_freq_hz) scaled to ``snr_db`` inside snr_band_hz."""
    spec = np.fft.rfft(noise)
    spec[np.fft.rfftfreq(len(noise), 1 / sr) > max_freq_hz] = 0
    noise = np.fft.irfft(spec, len(noise))
    p_sig, p_noise = _band_power(y, sr, snr_band_hz), _band_power(noise, sr, snr_band_hz)
    if p_sig <= 0 or p_noise <= 0:                            # silent clip or silent noise
        return y
    gain = np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return (y + gain * noise).astype(np.float32)


# ------------------------------------------------------------------ random combination
def source_sample_rates(raw_dirs: list[Path]) -> dict[str, int]:
    """{wav file name: original sample rate}, read from the file headers (fast)."""
    import os

    import soundfile as sf
    rates = {}
    for d in raw_dirs:
        for folder, _, files in os.walk(d, followlinks=True):
            for name in files:
                if name.lower().endswith(".wav"):
                    rates[name] = sf.info(os.path.join(folder, name)).samplerate
    return rates


def sample_rng(seed: int, sample_id: str, copy: int) -> np.random.Generator:
    """Same seed + clip + copy number -> same augmentation, whatever the processing order."""
    return np.random.default_rng([seed, zlib.crc32(str(sample_id).encode()), copy])


class WaveformAugmenter:
    """aug(x, orig_duration_sec, rng, dataset) -> (augmented 8 s clip, parameters used)."""

    def __init__(self, cfg: dict, ops: tuple[str, ...] = OPS):
        if not ops or set(ops) - set(OPS):
            raise ValueError(f"ops must be a non-empty subset of {OPS}")
        self.cfg, self.ops = cfg, tuple(o for o in OPS if o in ops)
        self.sr, self.n = cfg["sr"], cfg["sample_len"]
        env = cfg["noise"].get("env_dir")
        self.env_files = sorted(Path(env).rglob("*.wav")) if env else []
        if env and not self.env_files:
            raise FileNotFoundError(f"noise.env_dir has no .wav files: {env}")

    def _noise(self, rng: np.random.Generator) -> np.ndarray:
        if self.env_files and rng.random() < 0.5:             # half environmental, half Gaussian
            x = load_audio(self.env_files[rng.integers(len(self.env_files))], self.sr)
            if len(x):
                return np.roll(fix_length(x, self.n)[0], rng.integers(self.n))
        return rng.standard_normal(self.n)

    def __call__(self, x: np.ndarray, orig_duration_sec: float, rng: np.random.Generator,
                 dataset: str = "icbhi", source_sr: int | None = None) -> tuple[np.ndarray, dict]:
        """``source_sr``: sample rate of the original recording, if known. Noise is then kept
        below source_sr / 2 too, because the clip itself has no content above that."""
        if x.shape != (self.n,):
            raise ValueError(f"expected shape ({self.n},), got {x.shape}")
        chosen = [o for o in self.ops if rng.random() < self.cfg[o]["prob"]]
        chosen = chosen or [self.ops[rng.integers(len(self.ops))]]
        info = {"aug_ops": "+".join(chosen), "aug_stretch_rate": None,
                "aug_shift_sec": None, "aug_snr_db": None, "aug_noise_max_hz": None}

        n_orig = max(1, min(int(round(orig_duration_sec * self.sr)), self.n))
        y = np.asarray(x[:n_orig], dtype=np.float32)          # one real breath, no repeats

        if "stretch" in chosen:
            lo, hi = self.cfg["stretch"]["rate"]
            lo = max(lo, n_orig / self.n)                     # never longer than 8 s: no cut
            rate = float(rng.uniform(lo, max(lo, hi)))
            y = time_stretch(y, rate)[:self.n]
            info["aug_stretch_rate"] = round(rate, 4)
        if "shift" in chosen:
            m = self.cfg["shift"]["max_fraction"]
            s = int(round(rng.uniform(-m, m) * len(y)))
            y = time_shift(y, s)
            info["aug_shift_sec"] = round(s / self.sr, 4)
        info["orig_duration_sec"] = round(len(y) / self.sr, 4)

        y, info["padded"], _ = fix_length(y, self.n)          # Member 1's circular padding
        if "noise" in chosen:
            c = self.cfg["noise"]
            snr = float(rng.uniform(*c["snr_db"]))
            top = float(c["max_freq_hz"][dataset])
            if source_sr:
                top = min(top, source_sr / 2)
            y = add_noise(y, self._noise(rng), snr, self.sr, c["snr_band_hz"], top)
            info["aug_snr_db"] = round(snr, 2)
            info["aug_noise_max_hz"] = int(top)
        y, info["silent"] = normalize_amplitude(y, "peak")
        return y.astype(np.float32), info
