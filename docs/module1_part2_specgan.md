# Module 1 Part 2 (revised): spectrogram GAN + waveform reconstruction (feasibility stage)

The direct waveform GAN (`src/gan`, see `module1_part2_gan.md`) is retained as a documented
negative result. This stage tests whether a spectrogram representation can be turned back into
Member 1-compatible audio **before** any spectrogram GAN is trained. Reconstruction quality of
real spectrograms is an upper bound for, not evidence of, GAN generation quality.

Code: `src/specgan/spectral.py` (representation and Griffin-Lim), `src/specgan/recon_feasibility.py`,
`src/specgan/tensor_check.py`, `tests/test_specgan.py`. Outputs (gitignored, local):
`runs/specgan/recon_feasibility/` (`results.json`, `gan_tensor_256x1000_check.json`,
`bandlimit_check.json`, `orig_vs_recon.png`, `audio/*.wav`).

## 1. Member 1 data format (verified on every strict GAN-train and validation array)

| | GAN-train | validation |
|---|---|---|
| cycles / patients | 3406 / 65 | 608 / 12 |
| Normal / Crackle / Wheeze / Both | 1729 / 1009 / 412 / 256 | 318 / 172 / 74 / 44 |
| shape, dtype, finite | all (128000,), float32, finite | same |
| peak abs value | exactly 1.0 for all (peak normalisation) | same |
| circularly padded / truncated | 99.8% / 0.2% | 99.8% / 0.2% |
| patients also in official test | 0 | 0 |
| median energy fraction above 4 kHz | 1.3e-5 | 1.8e-5 |

Settings (`configs/preprocess.yaml`): 16 kHz, 8 s, circular padding, start truncation, peak
normalisation, float32. GAN-train/validation patient overlap: 0. Unchanged open issue: one
training recording is excluded by a split-file name mismatch (see `module1_part2_gan.md` §3).

## 2. Representation

`X = STFT(x)` (periodic Hann, centred, reflect padding);
`S = log(max(|X|, 1e-5))`, linearly mapped from `[log 1e-5, log(n_fft/2)]` to `[-1, 1]`.
For a peak-normalised signal `|X| <= n_fft/2`, so the scaling is fixed and data-independent.
Phase is re-estimated with fast Griffin-Lim (100 iterations, momentum 0.99, fixed seed), and the
output is peak-normalised as in Member 1's `normalize_amplitude`.

## 3. Feasibility experiment

Setup: 16 seeded cycles per class from strict GAN-train and 16 per class from strict validation
(both inside the official training partition; no test data). Candidate STFTs: 256/64, 512/128 and
1024/256 (n_fft/hop). Values are medians.

| | 256 / 64 | **512 / 128** | 1024 / 256 |
|---|---|---|---|
| window / hop / bin width | 16 ms / 4 ms / 62.5 Hz | 32 ms / 8 ms / 31.25 Hz | 64 ms / 16 ms / 15.6 Hz |
| true-phase round-trip SNR (transform only) | 127 dB | 128 dB | 118 dB |
| spectral convergence, val | 0.35 | 0.31 | 0.28 |
| log-spectral distance, val | 2.1 dB | 1.7 dB | 1.5 dB |
| 16 ms envelope correlation, val | 0.99 | 0.97 | 0.90 |
| log-mel MAE, val | 1.48 dB | 0.62 dB | 0.52 dB |
| diagnostic CNN agreement, original vs reconstructed (val, n = 64) | 0.70 | 0.91 | 0.95 |
| diagnostic CNN balanced accuracy, original → reconstructed | 0.45 → 0.42 | 0.45 → 0.45 | 0.45 → 0.42 |
| crackle class: transient rate, GAN-train (orig → recon) | 2.25 → 1.75 /s | 2.25 → 2.19 /s | 2.25 → 1.81 /s |
| wheeze class: local tonality, val (orig → recon) | 19.0 → 17.0 dB | 19.0 → 18.6 dB | 19.0 → 18.8 dB |
| Griffin-Lim time per clip (RTX 2050) | 0.08 s | 0.08 s | 0.08 s |

All reconstructions were 128000 samples, mono, float32, finite, with peak 1.0.

Per-class crackle proxies (150-2000 Hz kurtosis and transient rate) and wheeze proxies (local
tonality) correlate with the originals at r >= 0.95 for 512/128 in every class. The diagnostic CNN
is only moderately reliable (0.46 balanced accuracy on real validation), so its agreement is
supporting evidence only.

**GAN tensor check** (`tensor_check.py`, 64 validation cycles):
- 256 × 1000 (512/128 with the Nyquist bin and last frame dropped) is indistinguishable from the
  full 257 × 1001 spectrogram: log-mel MAE 0.53 vs 0.57 dB, CNN agreement 0.94 vs 0.94.
- A 0-4 kHz crop (128 × 1000) was **rejected**. Although that band holds almost no energy, zeroing
  it changed log-mel features by 11 dB. Downstream Mel/MFCC/CQT features would see this as a
  trivial real/synthetic cue.

## 4. Limitations

- Griffin-Lim does not recover the original phase. The waveform SNR is about −2.4 dB, so
  sample-level comparison is meaningless, and spectral convergence stays at 0.25-0.35.
- Stationary narrow-band lines (long-term tonal excess) lose 1-3 dB, most for Crackle and
  Wheeze. Typical Griffin-Lim "phasiness" may be audible.
- Short transients are slightly smeared: the median transient-rate ratio is 0.95.
- The low spectral centroid (about 10-40 Hz on power) shows that the energy of ICBHI cycles is
  dominated by very low-frequency content, so log scaling is essential.
- 99.8% of cycles are circularly padded repetitions of a shorter cycle. Generated spectrograms
  must reproduce this structure to look like Member 1's data.
- The sample is small (16 per class per split), and no formal listening test was done.

## 5. Recommended parameters

Use n_fft 512, hop 128, a periodic Hann window, a 1e-5 log floor and fixed [-1, 1] scaling.
The GAN tensor is 1 × 256 × 1000. Invert with Griffin-Lim (100 iterations, momentum 0.99), then
peak-normalise.
