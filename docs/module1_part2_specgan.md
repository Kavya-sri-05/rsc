# Module 1 Part 2 (final approach): conditional spectrogram GAN + Griffin-Lim reconstruction

## Handover summary (read this first)

**Status: pilot complete, quality criteria NOT met. No synthetic audio is approved for training.**
- Implementation, unit tests, integration pipeline and the planned 1000-step pilot are complete.
- The step-500 and step-1000 checkpoints were evaluated against the criteria fixed before
  training. Both fail. The best one (step 1000, EMA) passes 3 of 6: conditioning, memorisation
  and stability. It fails diversity, acoustic descriptors and fidelity (§8).
- Realistic generation is **not supported by the evidence**.
- Any benefit to downstream classification is **unknown**: no downstream experiment has been run.
- SPRSound is **implemented and verified on the real dataset** (§10):
  - the raw release audit, Member 1's preprocessing and its outputs;
  - splits for all four tasks under both protocols;
  - real-only manifests;
  - representation and feature compatibility;
  - a 2-step GAN smoke test.

  **No SPRSound GAN has been trained or evaluated.** The task and the protocol are still team
  decisions.
- No synthetic dataset has been produced. The only synthetic files are evaluation
  clips and two 8-cycle pipeline-test previews marked `quality_status=unvalidated`, which stay local.

**Member 3 does not need the GAN to proceed, for either dataset.** Use Member 1's preprocessed
arrays and manifests exactly as before:
- ICBHI: `data/processed_recovered/icbhi/cycle/manifest_{train,test}.csv`, or `data/processed/...`.
- SPRSound, after Member 1's preprocessing: `data/processed/sprsound/<event|record>/manifest_<split>.csv`.

No GAN checkpoint, synthetic audio or extra dependency is required.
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
| `integration.py` | optional, leakage-checked merge of real strict-train and synthetic manifests (ICBHI or SPRSound) |
| `protocols.py` | dataset dispatch: split building and official-test patient IDs (ICBHI / SPRSound) |
| `sprsound.py` | SPRSound task registry (Tasks 1-1/1-2/2-1/2-2 from `src/labels.py`), patient-disjoint split |
| `memprobe.py` | measured GPU memory per batch size |
| `configs/specgan_icbhi.yaml` | all settings (data/split identical to the waveform GAN) |
| `configs/specgan_sprsound.yaml` | SPRSound: same model/representation, own output folders, `data.task` required |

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

# ---- SPRSound (§10); <T> = 1-1 | 1-2 | 2-1 | 2-2 (team decision)
python -m src.verify_data                                   # Member 1: expects 1949 / 734 / 871
python -m src.specgan.sprsound_check                        # aggregate raw-release audit (headers + json)
python -m src.preprocess --dataset sprsound --workers 1     # Member 1's preprocessing, unchanged (~2 min)
python -m src.specgan.sprsound_validate                     # arrays, labels, all task splits, representation
python -m src.specgan.protocols --config configs/specgan_sprsound.yaml --set data.task=<T>
python -m src.specgan.integration --config configs/specgan_sprsound.yaml --set data.task=<T> \
    --out data/merged/sprsound_task<T>_real_only.csv        # real-only training manifest
# training / generation only after SPRSound criteria are pre-registered (§10):
python -m src.specgan.train --config configs/specgan_sprsound.yaml --set data.task=<T> --run-name <run>
python -m src.specgan.contract_check --config configs/specgan_sprsound.yaml --set data.task=<T> \
    --synthetic-dir data/synthetic_specgan_preview/sprsound/<level>/<run>_s<step>_seed<seed>
```

Outputs, all gitignored and on E:
- `checkpoints/specgan/<run>/`: checkpoints.
- `runs/specgan/<run>/`: config, criteria, training log, sample images, evaluations.
- `data/synthetic_specgan_preview/`: preview audio and manifests.

## 8. Pilot status (`specgan_pilot`, strict, seed 42, batch 8, planned 1000 G updates)

**All 1000 planned generator updates completed; the pre-registered criteria are not met.**

Run history:
- Session 1 stopped after step 460 when the laptop crashed (C: drive full).
- The run was resumed from the step-400 checkpoint with the same configuration. Only
  `ckpt_every` changed (100 -> 50), which affects saving, not training. Steps 410-460 reproduced
  the first session's log exactly, so this is one continuous run.
- One resume attempt was stopped at step 440 when an unrelated HP background service
  (`HPSysInfoCap`) took about 16 GB of commit memory. It was discarded.
- The evaluator's generator forward pass was split into chunks of 4 to fit in 4 GB. Latents,
  sample sizes, metrics and `criteria.json` were not changed.

### Results against the fixed criteria

48 synthetic cycles per class, 32 latents for the label swap, all inverted with Griffin-Lim.
References are up to 48 real cycles per class from strict GAN-train and validation.

| criterion | threshold | 500 EMA | 500 raw | 1000 EMA | 1000 raw |
|---|---|---|---|---|---|
| C1 CNN balanced accuracy | >= 0.35 | 0.26 | 0.22 | **0.47** | 0.22 |
| C1 label-swap match | >= 0.35 | 0.25 | 0.21 | **0.48** | 0.23 |
| C2 diversity, log-mel (worst class) | >= 0.50 | 0.29 | 0.36 | 0.30 | 0.28 |
| C2 diversity, CNN embedding (worst class) | >= 0.50 | 0.49 | 0.48 | 0.45 | 0.52 |
| C3 descriptors inside real p10-p90 | >= 0.80 | 0.25 | 0.25 | 0.63 | 0.50 |
| C4 near-copies of training cycles | <= 0.10 | 0.00 | 0.00 | 0.00 | 0.00 |
| C5 Frechet distance to reconstructed real | <= 6.06 | 95.4 | 69.8 | 21.1 | 20.6 |
| C6 stability | finite, std >= 0.05 | pass | pass | pass | pass |
| **criteria passed (of 6)** | all | 2 | 2 | **3** | 2 |

Reference: on real validation audio the diagnostic CNN scores 0.43 (original) and 0.42
(Griffin-Lim). Real validation vs real train Frechet distance is 2.0.

### Acoustic descriptors, step 1000 EMA (class medians)

Real = Griffin-Lim reconstructions of real training cycles, i.e. the generator's ceiling.

| | Normal real / syn | Crackle real / syn | Wheeze real / syn | Both real / syn |
|---|---|---|---|---|
| breathing periodicity | 0.62 / 0.30 | 0.63 / 0.30 | 0.60 / 0.31 | 0.59 / 0.27 |
| envelope modulation | 0.64 / 0.46 | 0.61 / 0.52 | 0.56 / 0.48 | 0.62 / 0.46 |
| spectral centroid (Hz) | 214 / 636 | 273 / 839 | 181 / 330 | 273 / 515 |
| transients per second | 2.3 / 1.0 | 2.4 / 1.1 | 5.1 / 1.1 | 1.9 / 0.8 |
| local (wheeze) tonality (dB) | 16.4 / 20.6 | 14.8 / 18.9 | 18.1 / 21.7 | 18.3 / 19.7 |
| stationary tonal lines (dB) | 3.9 / 8.9 | 3.5 / 8.7 | 4.1 / 9.6 | 4.9 / 7.5 |

### Interpretation

- **Class conditioning: partial and not robust.** Only the step-1000 EMA generator passes C1. The
  raw generator at the same step is at chance. Recall is uneven: Crackle 0.88, Both 0.83,
  Wheeze 0.17, Normal 0.00. The CNN is weak on real audio, and the synthetic audio lies far from
  the data it was trained on, so its predictions are weak evidence.
- **Breathing structure: not reproduced.** Periodicity is about half the real value in every class.
- **Crackles: weak.** Transient rates are inside the wide real range but about half the real
  median, and as high for Wheeze as for Crackle.
- **Wheezes: not class-specific.** Tonality is raised in every class, including Normal and Crackle.
  Stationary tonal lines are about twice the level in reconstructed real audio. Griffin-Lim
  lowers this measure on real audio, so the excess comes from the generator.
- **Diversity: too low** in log-mel space for Normal, Crackle and Both.
- **Memorisation:** no near-copies found by this one embedding-distance test. Because synthetic
  audio is far from all real audio, this is weak evidence.
- Step 1000 is better than step 500 on C1, C3 and C5. One run with one seed cannot show whether
  longer training would pass.
- No formal listening test has been done.

### Comparison with the waveform GAN (indicative only)

The waveform runs stopped at 500 steps or fewer, and sample counts differ.

| | waveform GAN (500-step runs, raw) | spectrogram GAN (step 1000, EMA) |
|---|---|---|
| CNN balanced accuracy | 0.25-0.36 (0.36 not replicated) | 0.47 (raw: 0.22) |
| label-swap match | 0.25-0.30 | 0.48 (raw: 0.23) |
| Frechet distance to real train | 34-44 | 21 |
| breathing periodicity (real about 0.6) | 0.26-0.44 | 0.27-0.31 |
| spectral centroid (real 181-274 Hz by class) | 27-50 Hz | 330-839 Hz |

The spectrogram GAN is closer to real audio in the CNN embedding and shows the first sign of class
conditioning, but its breathing structure is no better. Neither model is suitable for augmentation.

### Resources

- Training: 1.39 GB peak GPU memory allocated (1.65 GB reserved), 1.3-1.4 s/step.
- Host commit memory used by training: **about 4.3-5.5 GB**. Start with at least 6 GB free, and
  10 GB free on C: because the page file grows there.
- The NVIDIA driver was updated by Windows (581.83 -> 610.91) after the step-500 evaluation and
  before the step-1000 evaluation. Training used 581.83 throughout.

**Preview** (`data/synthetic_specgan_preview/icbhi/cycle/specgan_pilot_s400_seed7/`):
- 2 cycles per class from the step-400 EMA generator, marked `quality_status=unvalidated`. The same
  check on step 1000 (`specgan_pilot_s1000_seed7/`) gave the same result: all_ok, and all 8 rows
  excluded by the default merge.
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
4. SPRSound uses the same interface: run the integration command with
   `--config configs/specgan_sprsound.yaml --set data.task=<T>` (§7). The real rows are the strict
   SPRSound GAN-train split for that task. Validation patients and every patient in any official
   test set are excluded, and test2022/test2023 stay untouched for evaluation. For Tasks 1-1 and 2-1,
   `label_id`/`label_name` hold the task label and Member 1's fine label is kept in
   `label_id_native`/`label_name_native`.
5. Synthetic waveforms match Member 1's format exactly (16 kHz, 8 s, 128000 samples, mono,
   float32, peak-normalised; ICBHI label ids 0-3, SPRSound ids in the task's class order). Noise, time-shift or VTLP augmentation and
   the Mel/MFCC/CQT branch can consume them without code changes.

## 10. SPRSound (verified on the real dataset; no GAN trained)

**Data availability:** the official release is installed under `data/raw/SPRSound`
(BioCAS2022 + BioCAS2023). It is not tracked by Git: the folder is Member 1's gitlink path, so
Git refuses to stage files inside it, and `/data/**` is gitignored as well.

**Source:** the official SPRSound release by the SJTU Yongfu research group, licensed CC-BY-4.0:
https://github.com/SJTU-YONGFU-RESEARCH-GRP/SPRSound. Clone or download it and copy the folders
so that Member 1's config (`configs/preprocess.yaml`) finds them:
```
data/raw/SPRSound/
├── BioCAS2022/
│   ├── train2022_wav/  train2022_json/          # 1949 recordings: the ONLY training data
│   └── test2022_wav/   test2022_json/{inter_test_json,intra_test_json}/   # 734
└── BioCAS2023/
    └── test2023_wav/   test2023_json/           # 871
```
Then run `python -m src.verify_data` and `python -m src.preprocess --dataset sprsound`
(Member 1's code, unchanged). The release also contains BioCAS2024/2025 test sets that Member 1's
config does not list. If the team adds them as splits, they are automatically treated as test
data by the leakage guard.

**Classification task: a team decision, not made here.** `data.task` must be set explicitly, and
every entry point refuses to run without it. Classes come from Member 1's `src/labels.py`. No ICBHI
class, weight or diagnostic CNN is reused.

| task | level | conditioning label | classes |
|---|---|---|---|
| 1-1 | event | `label_binary` | Normal, Adventitious |
| 1-2 | event | `label_name` | Normal, Rhonchi, Wheeze, Stridor, Coarse Crackle, Fine Crackle, Wheeze+Crackle |
| 2-1 | record | `label_3class` | Normal, Adventitious, Poor Quality |
| 2-2 | record | `label_name` | Normal, CAS, DAS, CAS & DAS, Poor Quality |

**Protocol** (`src/specgan/sprsound.py`; follows the official rule "for training, use the BioCAS 2022 training data"):
- **Training pool:** Member 1's `train` split, i.e. BioCAS 2022 train.
- **Test sets:** test2022 (inter/intra), test2023 and any later configured test year. They are
  never loaded as audio and never used for training, validation, model selection or tuning.
  Only their patient IDs are read, from file names and manifest `patient_id` values, to guard
  against leakage.
- **`strict` (default):** train patients who appear in any test set are removed. The 2022
  intra-patient test set shares patients with train by design. Train, validation and test are
  then fully patient-disjoint.
  - `strict` refuses to run if no test patient IDs can be found.
- **`official`:** the whole BioCAS 2022 train split is eligible. It is challenge-comparable but
  not patient-disjoint.
- **Validation:** 15% of the eligible patients, chosen by the same seeded patient-level stratified
  search as ICBHI.
  - Classes with fewer than two eligible patients (likely, e.g., Stridor) cannot be on both sides.
  - They stay train-only and are listed in `split_summary.json["val_optional_classes"]`.
- **Patient-ID handling:** IDs are compared in a canonical form, so leading zeros or float
  parsing in CSVs cannot hide an overlap.

**Verified (code level, `tests/test_specgan_sprsound.py`, fake data):**
- Task resolution matches Member 1's labels.
- Strict split excludes intra-patient and test2023 patients, with zero overlaps.
- Coarse-task relabelling keeps the native labels.
- Strict refuses to run without test IDs; a missing dataset gives an actionable error.
- Tiny CPU train -> generate -> merge pipeline works:
  - `dataset=sprsound`, `level=event`, null patient_id, `label_binary` set;
  - unvalidated rows excluded by default;
  - validation patients refused.
- Evaluation refuses SPRSound.

### Real-data verification results

All results below are aggregate. Detailed JSON is kept locally in `runs/sprsound_check/`
(gitignored).

**Raw release** (`src.specgan.sprsound_check`; Member 1's `verify_data` reports OK):

| split | wav / json | patients | record labels (N / CAS / DAS / CAS&DAS / PQ) | events |
|---|---|---|---|---|
| train (BioCAS2022) | 1949 / 1949 | 251 | 1303 / 126 / 248 / 95 / 177 | 6656 |
| test2022 (inter 355 + intra 379 json) | 734 / 734 | 203 | 482 / 107 / 99 / 36 / 10 | 2433 |
| test2023 | 871 / 871 | 93 | 539 / 135 / 133 / 21 / 43 | 3124 |

Release integrity:
- No missing pairs, duplicate stems, unreadable WAVs or invalid JSON.
- No bad file names, unknown record or event labels, or missing `record_annotation`.
- No events with bad start/end times or ending after the audio.
- **All audio is 8 kHz, mono, PCM16.** Recordings last 9.2-15.4 s (median 9.2 s); a few test2023
  files are shorter.
- Training events per class: Normal 5159, Fine Crackle 912, Wheeze 452, Coarse Crackle 49,
  Rhonchi 39, Wheeze+Crackle 30, Stridor 15. Event durations: median 1.2 s, p95 2.3 s, max 7.2 s.

Patient overlap with train:
- test2022 *intra*: 162 of its 162 patients, by design.
- test2022 *inter*: 0 of 41.
- test2023: 0.

**Member 1's preprocessing** (`python -m src.preprocess --dataset sprsound --workers 1`, unmodified):
- Exit 0, with 0 warnings and 0 skipped items. ICBHI outputs were not touched.
- Output counts equal the raw annotation counts:
  - events 6656 / 2433 / 3124;
  - records 1949 / 734 / 871 for train / test2022 / test2023.
- **All 15,767 arrays** are 128000-sample float32, finite and peak-normalised to 1, with 0 silent.
- Labels:
  - `label_name` uses Member 1's vocabulary;
  - `label_id` follows the class order in `src/labels.py`;
  - `label_binary` and `label_3class` are consistent with `spr_event_binary` and `spr_record_3class`.
- The test2022 `subset` column is filled (inter/intra).
- Every event clip is circularly padded (median original length 1.2 s). Almost every record is
  truncated to the first 8 s.
- Member 1's own real-data test (`tests/test_preprocessing.py`) now runs and passes.

**Splits** (`split_summary.json` per task and protocol; validation fraction 15%, seed 42; all
splits have 0 train/val patient overlap and conserve all rows):

| task / protocol | GAN-train rows (patients) | val rows (patients) | excluded rows (patients) | train-test patient overlap |
|---|---|---|---|---|
| 1-1 strict | 1880 (72) | 335 (13) | 4441 (158) | 0 |
| 1-1 official | 5658 (207) | 998 (36) | 0 | 132 |
| 1-2 strict | 1855 (72) | 360 (13) | 4441 (158) | 0 |
| 1-2 official | 5584 (207) | 1072 (36) | 0 | 135 |
| 2-1 strict | 537 (76) | 92 (13) | 1320 (162) | 0 |
| 2-1 official | 1656 (213) | 293 (38) | 0 | 135 |
| 2-2 strict | 529 (76) | 100 (13) | 1320 (162) | 0 |
| 2-2 official | 1657 (213) | 292 (38) | 0 | 140 |

GAN-train class counts:
- **Task 1-2, strict:** Normal 1702, Fine Crackle 79, Wheeze 54, Rhonchi 11, Wheeze+Crackle 6,
  Coarse Crackle 2, Stridor 1. Stridor (1 patient) is train-only.
- **Task 1-2, official:** Normal 4259, Fine Crackle 796, Wheeze 414, Coarse Crackle 41, Rhonchi 36,
  Wheeze+Crackle 24, Stridor 14.
- **Task 2-2, strict:** Normal 423, Poor Quality 38, DAS 35, CAS 23, CAS & DAS 10.
- **Task 2-2, official:** Normal 1107, DAS 211, Poor Quality 151, CAS 106, CAS & DAS 82.

**Protocol consequence: a team decision.** The *official benchmark* protocol trains on all of
BioCAS2022 train. Its intra-patient test set therefore shares every one of its patients with
training; only the inter-patient set and test2023 are patient-independent. The *strict* protocol
removes those 162 patients, about 65% of the training patients. That leaves too few examples to
train or evaluate a GAN for the rarest Task 1-2 classes.

Rules for both protocols:
- Under the official protocol, Member 3 should use Member 1's manifests directly.
  `src.specgan.integration` (synthetic merging) is strict-only on purpose: synthetic data from a
  GAN trained on intra-test patients would leak into the intra-patient evaluation.
- Real-only strict manifests were built and checked for all four tasks: rows as above, split
  `train` only, 0 test paths, 0 format violations. Outputs are in
  `data/merged/sprsound_task<T>_real_only.csv`.

**Representation** (`sprsound_validate`; 13 Task 1-2 and 10 Task 2-2 training clips covering
every class):
- GAN tensor 1 × 256 × 1000, range [-1, 0.87].
- Griffin-Lim reconstructions are 128000-sample float32, finite, with peak exactly 1.
- STFT/Mel/MFCC/CQT/time-stretch features of both originals and reconstructions have the same
  shapes and dtypes as an ICBHI cycle.
- **However, 96-99.7% of the 4-8 kHz bins sit at the log floor**, because the source is 8 kHz.
  About half the GAN tensor carries no information for SPRSound.

**GAN smoke test (not an experiment):** Task 1-2, strict, 2 training steps, on GPU under the
resource watchdog.
- Losses are finite; peak GPU memory 1.37 GB allocated.
- One clip per class was generated (7 clips); they pass `contract_check` (`all_ok`).
  - Manifest: null `patient_id`, correct `label_binary`, `quality_status=unvalidated`.
- The default merge excluded all 7. These clips are noise from an untrained model, kept only
  locally as a pipeline check (`data/synthetic_specgan_preview/sprsound/...`).

**Still required before any SPRSound GAN experiment:**
1. The team fixes `data.task` and the protocol (see the consequence above).
2. Representation decision for SPRSound:
   - 8 kHz source, so the upper half of the spectrogram is empty;
   - events of about 1.2 s padded to 8 s, so an event-level GAN would mostly learn the padding.
   - Options are a band-limited or shorter-clip variant. That is a design change, not made here.
3. A SPRSound diagnostic classifier (trained on SPRSound GAN-train, selected on SPRSound
   validation) and pre-registered criteria. `src.specgan.evaluate` deliberately raises
   `NotImplementedError` for SPRSound until these exist.
4. Only then a bounded pilot. No SPRSound GAN has been trained, and no usable SPRSound synthetic
   audio exists.

## 11. Limitations

- The pilot failed its quality criteria (§8). It is a single run with one seed, and no synthetic
  data is validated.
- Griffin-Lim artefacts (§4) are part of every synthetic waveform. Synthetic audio should be
  compared with Griffin-Lim-reconstructed real audio as well as originals (built into
  `evaluate.py`).
- The diagnostic CNN reaches 0.43-0.46 balanced accuracy on real validation, so it gives weak
  evidence of class conditioning. Listening remains necessary.
- Host memory on this laptop (16 GB RAM, page file on a nearly full C:) limits training. Background
  services and Windows Update interrupted runs; check free commit memory first.

## 12. Remaining steps

1. Downstream members proceed with real data only, handling class imbalance with class-weighted
   loss or balanced sampling plus the conventional augmentations owned by Members 3 and 4.
2. Report the GAN in the project as an evaluated negative result: pipeline complete, audio quality
   insufficient.
3. Optional, only by team decision: resume this run beyond 1000 steps. Set a new step limit in
   advance and keep the same `criteria.json`. Nothing in §8 guarantees improvement.
4. SPRSound: the team fixes the task and the protocol (§10). Member 3 can use Member 1's
   SPRSound manifests, or the strict real-only manifests, immediately. GAN work for SPRSound
   stays optional and needs a representation decision and its own criteria first.
