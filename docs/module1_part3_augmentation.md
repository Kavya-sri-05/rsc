# Module 1 Part 3: waveform augmentation (Member 3)

Noise addition, time shifting and time stretching for **training clips only**. Input and output
have Member 1's format: float32, 128000 samples (8 s at 16 kHz), peak 1.

| File | Purpose |
|---|---|
| `src/augment/waveform.py` | the three operations and `WaveformAugmenter`, which combines them |
| `src/augment/generate.py` | writes augmented copies and their manifest |
| `src/augment/preview.py` | .wav files and a plot of each operation on one clip |
| `configs/augment.yaml` | all parameters |
| `tests/test_augment.py` | tests (no dataset or torch needed) |

## Commands
```bash
python -m pytest -q tests/test_augment.py
python -m src.augment.preview  --manifest data/merged/icbhi_real_only.csv --label Crackle
python -m src.augment.generate --manifest data/merged/icbhi_real_only.csv --name icbhi_v1
python -m src.augment.generate --manifest data/merged/icbhi_real_only.csv --name icbhi_noise --ops noise
```
Output goes to `data/augmented/<name>/` (gitignored).

## Design decisions
1. **Stretch and shift act on the original breath, not on the padded 8 s.** Short clips are the
   same breath repeated. The breath is cut out using `orig_duration_sec`, changed, and padded
   again with Member 1's `fix_length`, so the output is still a clean repetition.
2. **Nothing is cut off.** The stretch rate is limited so the breath never exceeds 8 s, because
   losing the end could remove the crackle that gives the clip its label.
3. **WSOLA instead of `librosa.effects.time_stretch`.** Measured on 100 real SPRSound Fine
   Crackle training events at rates 0.9 and 1.1: crackle sharpness (150-2000 Hz kurtosis) kept
   was 0.43 of the original with the phase vocoder (n_fft 512), 0.40 (n_fft 2048), and 1.01
   with WSOLA. Wheeze tonality was unchanged by all three.
4. **SNR is measured in 100-2000 Hz**, not over the full band, because low-frequency rumble can
   dominate the total power and would make the noise louder than intended.
5. **Noise stops where the original recording stops.** A file recorded at 4 kHz has no sound
   above 2 kHz even after resampling to 16 kHz, and noise there would mark augmented clips.
   The limit is half the original sample rate, read from the raw .wav header (ICBHI devices
   differ; SPRSound is 8 kHz), and at most `noise.max_freq_hz`. Detecting it from the clip's
   own spectrum was tried and rejected: breath energy fades out long before that limit.
6. **Stretched breaths end on their original last samples** (a 32 ms crossfade), so the joins
   made by circular padding are no smoother or rougher than in Member 1's clips. Without
   this, the first ICBHI preview showed a click at every repeat of a stretched breath.
7. **Every class is augmented equally by default.** If only minority classes were noisy, a model
   could learn "noise = abnormal".
8. **Copies keep the parent's `patient_id`**, so patient-wise splits remain leak-free.
9. **Reproducible:** seed + sample_id + copy number fully determine a copy.

## For Member 4 and later modules
- Extra manifest columns: `augmented`, `parent_sample_id`, `aug_ops`, `aug_stretch_rate`,
  `aug_shift_sec`, `aug_snr_db`, `aug_noise_max_hz`. `orig_duration_sec` is updated to the stretched length.
- Load every row with `np.load(f"{row.data_root}/{row.npy_path}")`. To train on real + augmented
  clips, `pd.concat` the `*_real_only.csv` manifest and this one.
- To augment on the fly instead, call `WaveformAugmenter(cfg)(x, orig_duration_sec, rng, dataset)`.

## Limitations
- Parameter ranges are starting values, not tuned ones. No effect on classification accuracy
  has been measured yet.
- Environmental noise needs a folder of .wav files in `noise.env_dir`; the default is Gaussian only.
- WSOLA can occasionally repeat or drop a single click.
