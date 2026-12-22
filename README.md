# Respiratory Sound Classification: Module 1 (Data Preparation & Preprocessing)

This repository implements **Module 1 - part1** of the architecture
*"Multi-View Time-Frequency Fusion with Ensemble DNN-LM Classifier"*, restricted to:

| Step | Implemented in |
|---|---|
| Dataset preparation (ICBHI 2017, SPRSound) | `src/datasets/icbhi.py`, `src/datasets/sprsound.py` |
| Resampling to 16 kHz | `src/audio_utils.py -> load_audio` |
| Breath-cycle / event segmentation | `src/preprocess.py` + dataset modules |
| Length fixing to 8 s (circular padding / truncation) | `src/audio_utils.py -> fix_length` |
| Amplitude normalisation | `src/audio_utils.py -> normalize_amplitude` |

**Intentionally NOT included** (training-only, belong to later steps): Conditional GAN,
noise addition, time shifting/stretching, VTLP, SpecAugment, and everything in Modules 2-5.
Apply those on the *training split only*, after this step.

---

## 1. Folder structure

```
rsc-preprocessing/
├── configs/
│   └── preprocess.yaml        # all parameters (sr, duration, padding, normalisation, splits)
├── data/
│   ├── ICBHI/                 # <-- put the ICBHI database here (empty now)
│   ├── SPRSound/              # <-- put the SPRSound repository here (empty now)
│   └── processed/             # <-- generated .npy files + manifests (auto-created)
├── src/
│   ├── config.py              # config + path helpers
│   ├── labels.py              # class lists and label mappings
│   ├── audio_utils.py         # load/resample, slice, fix length, normalise
│   ├── datasets/
│   │   ├── icbhi.py           # ICBHI parsing + official split
│   │   └── sprsound.py        # SPRSound json parsing (event + record level)
│   ├── preprocess.py          # main pipeline (CLI)
│   └── verify_data.py         # checks that the data folders are filled correctly
├── tests/test_preprocessing.py # real-data preprocessing tests and helper checks
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 2. Setup in VS Code, step by step

**Prerequisites:** Python 3.9-3.12, VS Code with the *Python* extension, Git (optional).

### Step 1: Open the project
```bash
cd path/to/rsc-preprocessing
code .
```
Open the VS Code terminal with **Ctrl + `** (Terminal -> New Terminal).

### Step 2: Create and activate a virtual environment

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
If PowerShell blocks the script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then in VS Code: **Ctrl+Shift+P -> "Python: Select Interpreter" -> choose `.venv`**.

### Step 3: Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Add the datasets

**ICBHI**: copy the *contents* of the ICBHI database (all `.wav` + `.txt` files, and
`ICBHI_challenge_train_test.txt`) into `data/raw/ICBHI/`. Sub-folders are fine.
```
data/raw/ICBHI/
├── 101_1b1_Al_sc_Meditron.wav
├── 101_1b1_Al_sc_Meditron.txt
├── ...
└── ICBHI_challenge_train_test.txt     # official patient-wise train/test split
```

**SPRSound**: copy the repository folders into `data/raw/SPRSound/` so it looks like:
```
data/raw/SPRSound/
├── BioCAS2022/
│   ├── train2022_wav/   train2022_json/
│   └── test2022_wav/    test2022_json/   (inter_test_json/, intra_test_json/)
└── BioCAS2023/
    └── test2023_wav/    test2023_json/
```
(You only need the splits you plan to use. Missing splits are skipped with a warning;
edit `sprsound.splits` in `configs/preprocess.yaml` to change what is processed.)

### Step 5: Verify the data folders
```bash
python -m src.verify_data
```
Expected: ICBHI ≈ 920 wav files with the split file `FOUND`; SPRSound counts of
1949 / 734 / 871 for train / test2022 / test2023.

### Step 6: Run a quick test first (optional but recommended)
```bash
pytest -q                                    # synthetic-data smoke tests
python -m src.preprocess --dataset icbhi --limit 5
```

### Step 7: Run the full preprocessing
```bash
python -m src.preprocess --dataset icbhi
python -m src.preprocess --dataset sprsound
# or everything, using 4 CPU processes:
python -m src.preprocess --dataset all --workers 4
```
A summary of sample counts per split/class (plus how many clips were padded/truncated) is
printed at the end.

---

## 3. What the pipeline does

For every recording:

1. **Load + resample** to 16 kHz mono (`audio.target_sr`).
2. **Segment**
   * **ICBHI**: one sample per annotated breath cycle (`start end crackle wheeze` rows in the `.txt`).
   * **SPRSound event level**: one sample per event, cut with `start`/`end` (milliseconds, converted to seconds) from the json.
   * **SPRSound record level**: the whole recording is one sample, labelled by `record_annotation`.
3. **Fix length to 8 s**: shorter clips are **circularly padded** (signal repeated), longer clips
   are truncated (from the start by default; `truncate_mode: center` is available).
4. **Amplitude normalisation**: peak normalisation to [-1, 1] by default (`peak | zscore | none`).
   All-zero clips are flagged as `silent`.

Segments shorter than `min_segment_sec` (0.05 s) are skipped and reported.

### Labels

| Dataset / task | Classes (id order) |
|---|---|
| ICBHI (cycle) | 0 Normal, 1 Crackle, 2 Wheeze, 3 Both |
| SPRSound Task 1-2 (event, 7 cls) | Normal, Rhonchi, Wheeze, Stridor, Coarse Crackle, Fine Crackle, Wheeze+Crackle |
| SPRSound Task 1-1 (event, binary) | `label_binary`: 0 Normal, 1 Adventitious |
| SPRSound Task 2-2 (record, 5 cls) | Normal, CAS, DAS, CAS & DAS, Poor Quality |
| SPRSound Task 2-1 (record, 3 cls) | `label_3class`: 0 Normal, 1 Adventitious, 2 Poor Quality |

---

## 4. Output

```
data/processed/
├── icbhi/cycle/
│   ├── train/*.npy                 # each file: float32 array, shape (128000,)  = 8 s @ 16 kHz
│   ├── test/*.npy
│   ├── manifest_train.csv
│   └── manifest_test.csv
└── sprsound/
    ├── event/{train,test2022,test2023}/*.npy   + manifest_<split>.csv
    └── record/{train,test2022,test2023}/*.npy  + manifest_<split>.csv
```

Manifest columns include: `sample_id, npy_path, dataset, level, split, source_file,
start_sec, end_sec, orig_duration_sec, padded, truncated, silent, label_id, label_name`
(+ `label_binary` / `label_3class` for SPRSound, `crackle, wheeze` for ICBHI, and
metadata such as `patient_id`, `device`, `chest_loc`, `age`, `gender`).

Loading a processed split in later modules:
```python
import numpy as np, pandas as pd
root = "data/processed"
df = pd.read_csv(f"{root}/icbhi/cycle/manifest_train.csv")
x = np.load(f"{root}/{df.npy_path[0]}")      # (128000,)
y = df.label_id[0]
```

> Disk use: ICBHI ≈ 6,898 cycles × 512 KB ≈ 3.5 GB in float32. Set `audio.dtype: float16`
> in the config to halve it.

---

## 5. Notes on the splits

* **ICBHI**: the official patient-wise 60/40 split file is used. If it is missing, a
  patient-wise random split is created (with a warning), which is **not comparable** with
  published results.
* **SPRSound**: the dataset README states that training uses the BioCAS 2022 training set
  and each challenge year ships only its own test set. The default config therefore uses
  `train` = BioCAS2022 train, `test2023` = BioCAS2023 test (871 records, matching the
  challenge paper) and `test2022` (with `inter`/`intra` stored in the `subset` column).
  The reference paper describes a "60/40" split; if you want that exact protocol, check the
  authors' code at https://github.com/deegy666/RSC-FTF.
* Some SPRSound test json files have no `record_annotation`; those recordings are simply
  skipped at record level (event level is unaffected).
* No validation set is created here. Carve one out of the **training split by patient**
  (using the `patient_id` column) so the same patient never appears in both.

---

## 6. Git

```bash
git init
git add .
git commit -m "Module 1: dataset preparation and preprocessing"
```
`.gitignore` excludes the datasets, processed arrays (`*.npy`, `*.wav`), virtual
environment and caches; the empty `data/` folders are kept via `.gitkeep`.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `No ICBHI .wav/.txt pairs found` | Files not in `data/raw/ICBHI/`; run `python -m src.verify_data` |
| `SPRSound split ... skipped (missing folder)` | Folder names differ from `configs/preprocess.yaml`; adjust `wav_dir` / `json_dir` |
| `ModuleNotFoundError: src` | Run commands from the project root with `python -m src.<module>` |
| Slow processing | Use `--workers 4` (or your CPU core count) |
| `librosa`/`soundfile` install problems on Linux | `sudo apt install libsndfile1` |

---

## 8. Module 1 Part 2: Conditional GAN (Member 2)

**Purpose:** optional, **training-only** augmentation of minority classes with class-conditional
GAN audio. Output matches this module's format exactly (16 kHz mono float32, 128000 samples,
peak-normalised). The preprocessing above is reused unchanged.

> **Status: the pipeline works, but synthetic audio quality is NOT sufficient. No synthetic
> audio is approved for training.** Later modules can (and currently should) use the real
> data only. No GAN checkpoint is needed for that.

| Part | Implemented in | Result |
|---|---|---|
| Conditional waveform GAN (WaveGAN generator, WGAN-GP critic) | `src/gan/` | Negative baseline: no reproducible class conditioning |
| Conditional spectrogram GAN + Griffin-Lim reconstruction (final approach) | `src/specgan/` | ICBHI pilot: 3 of 6 pre-registered quality criteria passed |
| Patient-wise GAN-train / validation splits, leakage guards | `src/gan/splits.py`, `src/specgan/protocols.py`, `src/specgan/sprsound.py` | 0 patient overlap (checked on real data) |
| Synthetic manifests with provenance; optional real + synthetic merge | `src/gan/synthetic.py`, `src/specgan/integration.py` | Unvalidated synthetic rows are excluded by default |
| Configs | `configs/gan_icbhi.yaml`, `configs/specgan_icbhi.yaml`, `configs/specgan_sprsound.yaml` | |

### 8.1 Extra dependencies (only needed to run the GAN)
```bash
pip install -r requirements-gan.txt --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
```
Verified with Python 3.14.3, torch 2.14.1+cu130 and an RTX 2050 (4 GB). The training settings
(batch 8, bf16) are sized for that GPU.

### 8.2 Data used

| Dataset | Real data used by the GAN | Notes |
|---|---|---|
| ICBHI | `data/processed_recovered/icbhi/cycle/` | Recovery re-run of this module with `--workers 1` (an earlier parallel run skipped 31 recordings). Shared clips are bit-identical to `data/processed`. |
| SPRSound | `data/processed/sprsound/<event\|record>/` | Standard output of Step 7. |

```bash
python -m src.preprocess --config configs/preprocess_recovered.yaml --dataset icbhi --workers 1
python -m src.preprocess --dataset sprsound --workers 1
```
> Caution: `--limit N` (Step 6) rewrites `manifest_<split>.csv` in the processed folder with only
> N recordings. Use it with a separate `processed_dir`, or re-run the full preprocessing afterwards.

**GAN data protocol** (official test data is never used for training, validation or tuning):
- **GAN-train / validation:** about 15% of the *training* patients are held out as validation,
  seed 42.
- **`strict` (default):** also removes training patients who appear in any official test set.
- For SPRSound the classification task must be chosen explicitly, with
  `--set data.task=1-1|1-2|2-1|2-2`. **The team has not fixed the task yet.**

### 8.3 Commands (run from the project root after the preprocessing above)
```bash
# patient-wise splits (written to data/splits/...)
python -m src.gan.splits                                                      # ICBHI: strict + official
python -m src.specgan.protocols --config configs/specgan_sprsound.yaml --set data.task=1-2

# conditional spectrogram GAN (final approach), ICBHI
python -m src.specgan.evaluate --run-name <run> --criteria-only               # fix quality criteria first
python -m src.specgan.train --run-name <run> [--resume auto]
python -m src.specgan.evaluate --run-name <run> --checkpoint checkpoints/specgan/<run>/step_0001000.pt
python -m src.specgan.generate --checkpoint checkpoints/specgan/<run>/step_0001000.pt \
    --counts Crackle=8 Wheeze=8 Both=8 --seed 7          # -> data/synthetic_specgan_preview/, quality_status=unvalidated
python -m src.specgan.contract_check --synthetic-dir data/synthetic_specgan_preview/icbhi/cycle/<run>_s1000_seed7

# conditional waveform GAN (baseline), ICBHI
python -m src.gan.diag_cnn --protocol strict                                  # frozen evaluation CNN
python -m src.gan.train --run-name <run>
python -m src.gan.evaluate --run-name <run>
python -m src.gan.generate --checkpoint checkpoints/gan/<run>/last.pt --counts Crackle=8 Wheeze=8 Both=8 --seed 7

# SPRSound checks (aggregate output only)
python -m src.specgan.sprsound_check                                          # raw-release audit
python -m src.specgan.sprsound_validate                                       # arrays, labels, splits, representation

# tests
python -m pytest -q tests/
```
Checkpoints, run outputs, splits and synthetic audio go to `checkpoints/`, `runs/` and `data/`.
All of these are gitignored. SPRSound GAN training uses `--config configs/specgan_sprsound.yaml`
plus a task, but it has not been run beyond a smoke test (see 8.5).

### 8.4 For Member 3: real-only training data
Nothing from the GAN is required. Use the manifests in section 4 as they are.
- ICBHI: `data/processed_recovered/icbhi/cycle/manifest_{train,test}.csv`, or `data/processed/...`.
- SPRSound: `data/processed/sprsound/<level>/manifest_<split>.csv`.
- In the SPRSound manifests `label_binary` / `label_3class` are stored as floats (e.g. `1.0`);
  cast them to `int`.

Optionally, one leakage-checked manifest of the strict GAN-train patients, which the same loader
can later reuse with validated synthetic rows. The command refuses to overwrite an existing `--out` file:
```bash
python -m src.specgan.integration --out data/merged/icbhi_real_only.csv
python -m src.specgan.integration --config configs/specgan_sprsound.yaml --set data.task=1-2 \
    --out data/merged/sprsound_task1-2_real_only.csv
```
```python
import numpy as np, pandas as pd
df = pd.read_csv("data/merged/icbhi_real_only.csv")
x = np.load(f"{df.data_root[0]}/{df.npy_path[0]}")      # (128000,) float32
```
- Synthetic rows have `synthetic=True`, a null `patient_id` and `split=train`, and carry
  generator provenance.
- **Only rows with `quality_status == "validated"` are merged.** None exist.
  `--include-unvalidated` is for pipeline testing only, never for model training.
- Keep validation and test sets real-only.

### 8.5 Results and limitations
- **ICBHI spectrogram GAN pilot** (1000 steps, 3406 GAN-train cycles from 65 patients): the best
  checkpoint passes **3 of 6** pre-registered criteria.
  - Passed: class conditioning, no near-copies, stability.
  - Failed: diversity, acoustic descriptors, Fréchet distance (21.1 vs ≤ 6.06).
  - **Realistic generation is not demonstrated.**
- **Waveform GAN:** no configuration showed reproducible class conditioning. It is kept as a
  documented negative result.
- **No downstream classification gain from GAN augmentation has been demonstrated**; no such
  experiment has been run.
- **SPRSound:** preprocessing, splits (all four tasks, both protocols), real-only manifests,
  reconstruction and feature compatibility were verified on the real dataset. The GAN had only a
  2-step smoke test: no training and no quality evaluation.
  - The strict protocol keeps only 72-76 of 243-251 training patients, because the 2022
    intra-patient test set shares all its patients with training.
  - SPRSound audio is 8 kHz, so the upper half of the spectrogram is empty.
  - The team must agree on the task and the protocol.
- **ICBHI:** one official-train recording (11 cycles) is skipped by this module because of a
  device-token mismatch with the split file. A fix is proposed but not applied
  (`docs/module1_part2_gan.md` §3).

**Detailed documentation:** [`docs/module1_part2_specgan.md`](docs/module1_part2_specgan.md)
(final approach, results, integration, SPRSound) and
[`docs/module1_part2_gan.md`](docs/module1_part2_gan.md) (waveform GAN record).

---

## 9. Module 1 Part 3: Waveform augmentation (Member 3)

**Purpose:** noise addition, time shifting and time stretching of **training clips only**.
Output keeps this module's format (16 kHz mono float32, 128000 samples, peak-normalised), so
later modules load augmented clips with the same code as real ones.

| Part | Implemented in |
|---|---|
| Noise, time shift, time stretch (WSOLA) | `src/augment/waveform.py` |
| Generate augmented copies + manifest | `src/augment/generate.py` |
| Listen to / plot each operation on one clip | `src/augment/preview.py` |
| Parameters (SNR 10-25 dB, shift up to ±50% of the cycle, stretch 0.9-1.1) | `configs/augment.yaml` |
| Tests (no dataset or GPU needed) | `tests/test_augment.py` |

### 9.1 Commands (after the real-only manifest from 8.4)
```bash
python -m pytest -q tests/test_augment.py
python -m src.augment.preview  --manifest data/merged/icbhi_real_only.csv --label Crackle
python -m src.augment.generate --manifest data/merged/icbhi_real_only.csv --name icbhi_v1
python -m src.augment.generate --manifest data/merged/icbhi_real_only.csv --name noise_only --ops noise   # ablation
```
Output: `data/augmented/<name>/` (`.npy` files + `manifest_train_augmented.csv`), gitignored.

### 9.2 Using the output (Member 4 onward)
- Every augmented row keeps its parent's `label_id`, `label_name` and `patient_id`; extra
  columns: `augmented`, `parent_sample_id`, `aug_ops`, `aug_stretch_rate`, `aug_shift_sec`,
  `aug_snr_db`, `aug_noise_max_hz`.
- Load a row with `np.load(f"{row.data_root}/{row.npy_path}")`. Train on real + augmented by
  concatenating `data/merged/icbhi_real_only.csv` and the augmented manifest.
- Validation and test sets stay real-only; the generator refuses rows whose `split` is not `train`.
- If validated GAN samples become available, rerun `generate` on the merged manifest. No code change is needed.

### 9.3 Results
- ICBHI (strict split, real only): 3,417 training cycles → 3,417 augmented copies
  (Normal 1,735, Crackle 1,014, Wheeze 412, Both 256); about 2 minutes on a laptop CPU.
- Noise is kept below half of each recording's original sample rate (read from the raw .wav),
  so augmented clips carry no high-frequency "augmented" cue.
- No effect on classification accuracy has been measured yet.

**Detailed documentation:** [`docs/module1_part3_augmentation.md`](docs/module1_part3_augmentation.md)
(design decisions, measurements, limitations).



# Member 4 – VTLP Augmentation, Preprocessing Validation and Integration

## 1. Overview

Member 4 is responsible for implementing Vocal Tract Length Perturbation (VTLP) audio augmentation, validating preprocessed respiratory sound data, and integrating real and augmented training samples.

The implementation supports:
- ICBHI 2017 respiratory sound dataset.
- SPRSound dataset.
- Four SPRSound classification tasks.
- Training-only VTLP augmentation.
- Integration of real and augmented training manifests.

The objective is to increase training-data diversity while maintaining label consistency and preventing validation and test data leakage.

## 2. Technologies Used

- Python 3
- NumPy
- Librosa
- Pandas
- PyYAML
- Pytest
- VS Code

## 3. VTLP Audio Augmentation

VTLP is a frequency-warping technique that simulates variations in vocal tract characteristics.

The implementation includes:
1. Short-Time Fourier Transform (STFT).
2. Piecewise-linear frequency warping.
3. Inverse Short-Time Fourier Transform (ISTFT).
4. Random gain adjustment.
5. Gaussian white-noise addition.

### Configuration

| Parameter | Value |
|---|---:|
| Target sample rate | 16,000 Hz |
| Audio duration | 8 seconds |
| Target samples | 128,000 |
| Frequency limit (F_hi) | 2,000 Hz |
| Alpha range | 0.90–1.10 |
| Gain range | 0.90–1.10 |
| Noise standard deviation | 0.001 |
| FFT size | 1,024 |
| Hop length | 256 |

Note: Parameters not explicitly specified in the reference paper are implementation choices.

## 4. Training-Only Augmentation Strategy

VTLP is applied only to training samples.

- Training data: Real and VTLP-augmented samples.
- Validation data: Real samples only.
- Test data: Real samples only.

Patient IDs and class labels are preserved during augmentation.

This ensures that augmented samples do not introduce patient-level leakage into validation or test partitions.

## 5. ICBHI Dataset Implementation

The ICBHI dataset was preprocessed and divided using a patient-wise strict split protocol.

### Results

- Real training samples: 3,406
- VTLP-augmented samples: 3,406
- Generated audio duration: 8 seconds per sample
- Target sample rate: 16 kHz
- All generated files passed the VTLP validation checks.

## 6. SPRSound Dataset Implementation

The SPRSound dataset was processed at both event and record levels.

Four classification tasks were supported:

| Task | Classification level | Number of classes |
|---|---|---:|
| Task 1-1 | Event | 2 |
| Task 1-2 | Event | 7 |
| Task 2-1 | Record | 3 |
| Task 2-2 | Record | 5 |

A strict patient-wise split protocol was used. Patients appearing in the official test partitions were excluded from the training pool.

### VTLP Generation Results

| Task | Real training samples | VTLP samples | Combined samples |
|---|---:|---:|---:|
| Task 1-1 | 1,880 | 1,880 | 3,760 |
| Task 1-2 | 1,855 | 1,855 | 3,710 |
| Task 2-1 | 537 | 537 | 1,074 |
| Task 2-2 | 529 | 529 | 1,058 |
| **Total** | **4,801** | **4,801** | **9,602** |

All four task-specific VTLP manifests passed validation:
- All generated audio files exist.
- All samples have the expected 128,000 samples.
- Augmented samples belong to the training partition.
- Original patient IDs and labels are preserved.

## 7. Real and VTLP Integration

The integration module is:

`src/augment/vtlp_integrate.py`

It combines real training manifests and VTLP-augmented manifests.

The integration process checks:
- Required manifest columns.
- Training-only augmentation.
- Valid augmentation type.
- Patient ID preservation.
- Parent sample ID consistency.
- Label vocabulary consistency.
- Unique sample IDs.
- Correct audio file paths.

The merged manifest identifies samples using:
- `augmentation_type = real`
- `augmentation_type = vtlp`

The `synthetic` field remains false because VTLP samples are augmented versions of real recordings, not GAN-generated synthetic recordings.

## 8. Important Source Files

| File | Responsibility |
|---|---|
| `src/augment/vtlp.py` | VTLP transformation |
| `src/augment/vtlp_generate.py` | Generate augmented audio |
| `src/augment/vtlp_validate.py` | Validate generated samples |
| `src/augment/vtlp_integrate.py` | Merge real and VTLP manifests |
| `configs/vtlp.yaml` | VTLP configuration |
| `tests/test_vtlp.py` | VTLP unit tests |
| `src/specgan/sprsound_check.py` | SPRSound dataset audit |
| `src/specgan/protocols.py` | SPRSound split generation |
| `src/specgan/sprsound_validate.py` | SPRSound manifest and split validation |

## 9. Testing and Validation

Regression tests were executed using:

```bash
python -m pytest -q tests/ --ignore=tests/test_specgan.py --ignore=tests/test_specgan_sprsound.py
```

Result:

```text
40 passed, 1 skipped
```

Additional validation confirmed:
- ICBHI VTLP generation: 3,406 samples.
- SPRSound VTLP generation: 4,801 samples.
- SPRSound merged manifests: 9,602 rows.
- Missing audio files in the four final SPRSound manifests: 0.
- Duplicate sample IDs: 0.

Note: PyTorch-dependent representation validation remains pending because PyTorch is not installed in the current environment.

## 10. Important Reproducibility Notes

- The random seed should be specified when generating VTLP samples.
- The configuration file should be retained with experiment outputs.
- Generated audio arrays and temporary datasets should not be committed to Git.
- The strict patient-wise split should be used for leakage-controlled experiments.
- Validation and test samples must remain unaugmented.

## 11. Conclusion

The Member 4 implementation provides a complete VTLP augmentation and integration workflow for ICBHI and all four SPRSound classification tasks.

The generated audio samples passed the available validation checks, the final SPRSound manifests passed file-integrity audits, and the regression test suite reported 40 passed tests and 1 skipped test.

PyTorch-dependent representation validation remains a separate pending check.

### Final Real + VTLP Integration

- Real training samples: 3,406
- VTLP-augmented samples: 3,406
- Combined training samples: 6,812
- Missing audio files: 0
- Duplicate sample IDs: 0
- Training-only validation: Passed

Final manifest:
`data/merged/icbhi_real_vtlp_final_v2.csv`
