# Module 1 Part 2 (final approach): conditional spectrogram GAN + Griffin-Lim reconstruction

## Handover summary (read this first)

**Status of experimental validation: incomplete.**
- Implementation, unit tests and the integration pipeline are complete.
- Spectrogram-GAN training is incomplete. The run reached step 460; the last resumable
  checkpoint is step 400 of a planned 1000. It is paused because of host memory (§8).
- Realistic or class-specific generation is **unvalidated**: no checkpoint has been evaluated.
- Any benefit to downstream classification is **unknown**: no downstream experiment has been run.
- SPRSound is **partially implemented**: manifest/provenance helpers only. No preprocessed data,
  split function or experiments exist (§10).
- No synthetic dataset has been produced. The only synthetic files are an 8-cycle pipeline-test
  preview marked `quality_status=unvalidated`, which stays local.

**Member 3 does not need the GAN to proceed.** Use Member 1's preprocessed ICBHI arrays and
manifests exactly as before (`data/processed_recovered/icbhi/cycle/manifest_{train,test}.csv`,
or `data/processed/...`). No GAN checkpoint, synthetic audio or extra dependency is required.
`requirements-gan.txt` (torch) is only needed to run this module.

If a single loader for real and synthetic rows is wanted later, see §9. Its default is
real-only plus *validated* synthetic rows, so unvalidated synthetic audio can never enter
training by accident.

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

## 6. Implementation (src/specgan)

| file | purpose |
|---|---|
| `spectral.py` | STFT, log mapping, Griffin-Lim, peak normalisation, STFT <-> GAN tensor conversion |
| `models.py` | `SpecGenerator` (4.32 M params), `SpecDiscriminator` (2.47 M params) |
| `train.py` | resumable hinge-loss training (EMA generator, bf16 autocast, exact-RNG resume) |
| `evaluate.py` | real / Griffin-Lim-real references, pre-registered criteria, checkpoint evaluation |
| `generate.py` | synthetic cycles + provenance manifest (`quality_status` column) |
| `contract_check.py` | downstream input-contract check (format, manifest, STFT/Mel/MFCC/CQT/time-stretch) |
| `integration.py` | optional, leakage-checked merge of real strict-train and synthetic manifests |
| `memprobe.py` | measured GPU memory per batch size |
| `configs/specgan_icbhi.yaml` | all settings (data/split identical to the waveform GAN) |

**STFT <-> GAN tensor conversion** (`spectral.py`, tested in `tests/test_specgan.py`):
- STFT log-spectrogram: (B, 257, 1001). Bins 0-256 cover 0-8000 Hz; frames 0-1000 cover 0-8 s.
- GAN tensor: (B, 1, 256, 1000). The Nyquist bin and the final centred frame are dropped.
- Restoration before Griffin-Lim:
  - The Nyquist bin is set to the log floor (-1, i.e. |X| = 1e-5).
  - Frame 1000 is a copy of frame 999.
  - The waveform is cut to exactly 128000 samples and peak-normalised.

**Log mapping** (measured on 384 real cycles, `criteria.json`):
- No top clipping: the maximum normalised value is 0.99994, and the maximum |X| is 0.9995 of the
  n_fft/2 bound.
- Median 1.2% of bins lie at the 1e-5 floor (-100 dB re full scale). One cycle had 67%, consistent
  with recordings originally sampled at 4 kHz, whose upper band is empty.
- The true-phase round trip is 118-128 dB SNR (§3).

**Models**
- Generator: z(128) -> Linear -> 256 × 4 × 16, then 6 residual up-blocks (×2 in both axes), each
  with class-conditional BatchNorm. Output conv -> tanh -> crop 256 × 1024 to 256 × 1000.
- Discriminator: 6 residual down-blocks with spectral norm, global sum pooling, linear output plus
  a projection class term.
- Loss: hinge.
- Optimiser: Adam with betas (0, 0.999), lr_G 1e-4, lr_D 4e-4, 2 D updates per G update.
- EMA generator: decay 0.999 with warm-up.

**GPU memory** (`memprobe.py`, one full training step on the RTX 2050):

| precision | batch | result |
|---|---|---|
| fp32 | 8 | out of memory (peak 2.28 GB allocated with only ~1.6 GB free) |
| bf16 autocast | 8 | OK: 1.36 GB peak allocated, 1.06 s/step |
| bf16 autocast | 16 | allocation failure |

The pilot therefore uses **batch 8, bf16, cudnn benchmark off**. During training the peak was
1.38 GB allocated and 1.68 GB reserved, at 1.2-1.3 s/step.

## 7. Commands

```bash
# criteria (once, before training; refuses to overwrite)
python -m src.specgan.evaluate --run-name specgan_pilot --criteria-only
# train / resume (checkpoints every 100 steps; kept at 500 and 1000)
python -m src.specgan.train --run-name specgan_pilot --resume auto
# evaluate (EMA and raw); never run while training is running
python -m src.specgan.evaluate --run-name specgan_pilot \
    --checkpoint checkpoints/specgan/specgan_pilot/step_0000500.pt checkpoints/specgan/specgan_pilot/step_0001000.pt
# small preview with provenance (quality_status=unvalidated unless all criteria pass)
python -m src.specgan.generate --checkpoint checkpoints/specgan/specgan_pilot/last.pt \
    --counts Normal=2 Crackle=2 Wheeze=2 Both=2 --seed 7
python -m src.specgan.contract_check --synthetic-dir data/synthetic_specgan_preview/icbhi/cycle/<run>_s<step>_seed<seed>
python -m src.specgan.integration --out data/merged/manifest_gan_train_real_only.csv       # real only
python -m src.specgan.integration --synthetic-dir <dir> --out <merged.csv>   # + VALIDATED synthetic only
python -m pytest -q --basetemp=runs/.cache/pytest tests/
```

Outputs, all gitignored and on E:
- `checkpoints/specgan/<run>/`: checkpoints.
- `runs/specgan/<run>/`: config, criteria, training log, sample images, evaluations.
- `data/synthetic_specgan_preview/`: preview audio and manifests.

## 8. Pilot status (`specgan_pilot`, strict, seed 42, batch 8, planned 1000 G updates)

**Training reached step 460; the last resumable checkpoint is step 400.**
- The laptop crashed (C: drive full during a software update) between steps 460 and 470.
- `checkpoints/specgan/specgan_pilot/last.pt` (step 400) was verified intact:
  - all weights and Adam states finite;
  - Adam step counts 400 (G) and 800 (D);
  - sampler and RNG states present;
  - data fingerprint, model, spectrogram and config hash identical to the current config.
- No step-500 checkpoint exists.

**Resuming is blocked by host memory, not by the code.** Windows commit memory had 0.55-2.9 GB
free, against at least 4 GB needed for a CUDA training process. The page file is system-managed
on C: at 2.6 GB.

**Evaluation of the step-400 checkpoint is also blocked.** Two CPU-only attempts (32 and 16
clips per class) were stopped by a resource watchdog when free commit fell below 0.4 / 0.5 GB,
during the real-reference stage. No evaluation numbers exist. The pre-registered
`criteria.json` is unchanged.

Training log, steps 10-460 (no evaluation):

| step | D hinge loss | D(real) | D(fake) | fake tensor std | real tensor std |
|---|---|---|---|---|---|
| 100 | 2.00 | -0.18 | -0.21 | 0.30 | 0.30 |
| 200 | 2.00 | -0.25 | -0.25 | 0.33 | 0.30 |
| 300 | 1.99 | 0.11 | 0.02 | 0.26 | 0.29 |
| 400 | 1.97 | -0.22 | -0.29 | 0.26 | 0.27 |
| 460 | 1.92 | -0.25 | -0.48 | 0.24 | 0.28 |

- All values are finite, and the tensor statistics stay close to real.
- The discriminator stayed near the hinge "no separation" point (loss about 2) until roughly
  step 400. It then began to separate (D(fake) falling).
- These values say nothing about audio quality, class conditioning or diversity. **No claim of
  realistic or class-specific generation is made.**

**Comparison with the waveform GAN:** only training behaviour can be compared.
- The waveform GAN had all-finite logs, but its critic input-gradient norm was about 5 and every
  configuration failed its class-conditioning gate (`module1_part2_gan.md`, §§8-11).
- A quality comparison needs the spectrogram-GAN evaluation that is blocked above.

**Preview** (`data/synthetic_specgan_preview/icbhi/cycle/specgan_pilot_s400_seed7/`):
- 2 cycles per class from the step-400 EMA generator, marked `quality_status=unvalidated`.
- Purpose: to exercise the pipeline, not as data for training.
- `contract_check.json`: all_ok. 128000 samples, float32, finite, peak 1. Manifest columns are a
  superset of Member 1's. patient_id is null, split is train, sample_ids are unique.
  STFT/Mel/MFCC/CQT and time-stretch accept the waveforms with the same shapes as a real cycle.
- Merge checks on the real data (audit before handover):
  - Default merge with this preview: 3406 real strict-train rows, **0 synthetic**. The 8
    unvalidated rows were excluded and counted.
  - Real-only merge: 3406 rows. No validation or official-test patients, labels consistent,
    and 50 random rows loaded through `data_root/npy_path` with no format violations.
  - Unvalidated rows are only merged with the explicit `--include-unvalidated` testing flag
    (used once, earlier, to exercise the pipeline).

## 9. Integration guide for Member 3 onward

1. Synthetic data is **optional and training-only**. Without it, nothing changes: train on Member
   1's manifests as before. No GAN file is needed.
2. To include it later, use a merged manifest from `src.specgan.integration`:
   - Load each row with `np.load(PROJECT_ROOT / row.data_root / row.npy_path)`.
   - Real rows have `synthetic=False` and `quality_status="real"`. Synthetic rows have
     `synthetic=True`, a null `patient_id` and full provenance.
   - **Only `quality_status == "validated"` synthetic rows are merged by default.** None exist
     yet. `--include-unvalidated` is for pipeline testing only, never for model training.
   - The real rows in the merged manifest are the strict GAN-train split. It excludes the GAN's
     12 validation patients and every patient who also appears in the official test partition.
     Synthetic cycles were generated by a model trained only on those patients. If you train
     downstream on a larger real set, keep its validation and test patients out of the GAN's
     training patients, or the synthetic data can leak information.
3. Keep validation and test sets real-only. Never put synthetic rows in a patient-wise split; the
   null patient_id makes them easy to filter.
4. Synthetic waveforms match Member 1's format exactly (16 kHz, 8 s, 128000 samples, mono,
   float32, peak-normalised, ICBHI label ids 0-3). Noise, time-shift or VTLP augmentation and
   the Mel/MFCC/CQT branch can consume them without code changes.

## 10. SPRSound (code review only, not experimentally validated)

Done now:
- The synthetic manifest helpers (`src/gan/synthetic.py`) are dataset-aware: `dataset`, `level`
  and dataset-specific label columns (e.g. `label_binary` for SPRSound events).
- The validator checks Member 1's dataset-independent core columns for non-ICBHI data.
- `generate.py` reads `data.dataset`, `data.level` and `data.synthetic_label_columns` from config.
- ICBHI behaviour and sample IDs are unchanged (tested).

Still required before any SPRSound run:
1. Member 1 must run SPRSound preprocessing. No processed SPRSound data exists yet.
2. A SPRSound split function. Official train vs test2022/test2023 patient overlap and validation
   patients are needed; `splits.py` is ICBHI-specific (official split file).
3. Choose the class set: 7 event classes (Task 1-2) or record classes (Task 2-x), and set
   `data.classes` and `data.synthetic_label_columns`.
4. SPRSound event segments are much shorter than 8 s and circularly padded. Check that the
   256 × 1000 representation still suits them.
5. A SPRSound diagnostic classifier and new pre-registered criteria. The ICBHI diagnostic CNN
   does not transfer.

## 11. Limitations

- The pilot is incomplete: 460 of 1000 steps, with a resumable checkpoint at 400. Generation
  quality is **unknown**, and no synthetic data is validated.
- Griffin-Lim artefacts (§4) are part of every synthetic waveform. Synthetic audio should be
  compared with Griffin-Lim-reconstructed real audio as well as originals (built into
  `evaluate.py`).
- The diagnostic CNN reaches 0.43-0.46 balanced accuracy on real validation, so it gives weak
  evidence of class conditioning. Listening remains necessary.
- Host memory on this laptop (16 GB RAM, a 2.6 GB page file on a nearly full C:) limits training
  and even CPU evaluation.

## 12. Remaining steps

1. Free at least 4 GB of commit memory. Either close background programs, or put an 8-16 GB page
   file on E: (System Properties → Performance → Virtual memory: press **Set** before OK, then
   restart).
2. `python -m src.specgan.train --run-name specgan_pilot --resume auto`: steps 400 → 1000, about
   13 minutes.
3. Evaluate the step-500 and step-1000 checkpoints (EMA and raw) against the existing
   `criteria.json` (§7).
4. Only if all of C1-C6 pass: generate the agreed number of minority-class cycles with
   `--quality-status validated`, run the contract check and merge, and update this document.
   Otherwise report a negative result. Downstream members then use real data with class
   weighting or balanced sampling.
