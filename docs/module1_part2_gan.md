# Module 1 Part 2: Conditional WaveGAN for minority-class waveform synthesis (ICBHI)

Status: data pipeline, model, training loop and tests implemented. Only smoke tests have been
run; **no full GAN training and no quality evaluation yet**.

## 1. Environment

| Item | Value |
|---|---|
| Python | 3.14.3 (existing `.venv`) |
| PyTorch | 2.14.1+cu130 (official index `download.pytorch.org/whl/cu130`, cp314 win_amd64 wheel) |
| GPU / driver | RTX 2050 4 GB, compute capability 8.6, driver 581.83 (supports CUDA 13.0) |
| Extra package | matplotlib |

Install (PowerShell). The C: drive is nearly full, so pip caches and temp files go to E::
```powershell
$env:PIP_CACHE_DIR="E:\FYP\cache\pip"; $env:TEMP="E:\FYP\cache\tmp"; $env:TMP="E:\FYP\cache\tmp"
.venv\Scripts\python.exe -m pip install "torch==2.14.1+cu130" --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python.exe -m pip install matplotlib
```
At run time, `MPLCONFIGDIR`, `CUDA_CACHE_PATH` and `TORCH_HOME` default to `runs/.cache/` (see
`runtime.cache_dir` in `configs/gan_icbhi.yaml`).

## 2. Data used by the GAN: recovered Module 1 outputs

The original run of `src.preprocess` skipped 31 recordings (269 cycles). All 31 files load
correctly in isolation, and the failures were clustered in two contiguous blocks of the job
order, consistent with temporary memory exhaustion during the original run rather than
corrupted files. The pipeline was re-run **unchanged**, sequentially, into a separate folder:

```powershell
.venv\Scripts\python.exe -m src.preprocess --dataset icbhi --workers 1 --config configs/preprocess_recovered.yaml
```

`configs/preprocess_recovered.yaml` differs from `configs/preprocess.yaml` only in
`processed_dir: data/processed_recovered`. `data/processed` was not modified.

Verification of the recovered output:

| | original `data/processed` | recovered `data/processed_recovered` |
|---|---|---|
| train cycles | 3898 | 4131 (+233 from 28 recordings: Crackle 184, Normal 39, Wheeze 5, Both 5) |
| test cycles | 2720 | 2756 (+36 from 3 recordings: Normal 36) = official test total |
| skipped items | 31 | 0 |
| shared samples | - | 6618/6618 arrays bit-identical, metadata identical |

## 3. Open issue: one train recording excluded by a split-file name mismatch (proposal only)

* One official-**train** recording (11 annotated cycles: 6 Normal, 5 Crackle) exists on disk under
  a different recording-device token than its entry in the official split file, so
  `src/datasets/icbhi.py` cannot match it and skips it with a `[WARN]`. This is why recovered
  train = 4131, official = 4142.
* ICBHI's own `filename_differences.txt` documents the same device-token inconsistency for other
  recordings of the same patient; the WAV header cannot distinguish the two devices.
* The patient is official-train only, so including the recording cannot cause test leakage.

**Proposed correction (for the Module 1 owner; not applied):** in `icbhi.collect_jobs`, if a
stem is missing from the split map, fall back to a key that ignores the device token
(`patient_recIndex_chestLoc_acqMode`), accept it only if the match is unique, and log the alias.
Do not rename the original files. Until then, these 11 train cycles are excluded from all GAN
experiments. Recording-level details are kept in a local, git-ignored audit file
(`data/audit/`).

## 4. Training-data protocols

The official ICBHI split is **not fully patient-disjoint**: two patients have recordings in
both the official train and test partitions (IDs recorded only in the local audit file).

| Protocol | Training data | Use |
|---|---|---|
| `strict` (default) | official train minus every cycle of patients that also appear in official test (117 cycles removed: Normal 10, Crackle 29, Wheeze 15, Both 63) | leakage-free GAN experiments |
| `official` | official train as published | benchmark comparability, for team discussion |

The official **test partition is identical in both protocols** and is never read by the GAN
code. Only test *patient IDs* are read from the official split file, for the strict filter.

Validation: about 15% of the eligible training patients, chosen by a seeded (`split_seed: 42`)
patient-level stratified random search (20,000 candidates; objective: per-class share of
cycles in validation as close as possible to 15%; every class present on both sides).

| | strict | official |
|---|---|---|
| GAN-train cycles / patients | 3406 / 65 | 3513 / 67 |
| val cycles / patients | 608 / 12 | 618 / 12 |
| GAN-train N / C / W / B | 1729 / 1009 / 412 / 256 | 1754 / 1024 / 426 / 309 |
| val N / C / W / B | 318 / 172 / 74 / 44 | 303 / 186 / 75 / 54 |
| train-val patient overlap | 0 | 0 |
| train/val - test patient overlap | 0 / 0 | 1 / 1 (inherent to the official split) |

```powershell
.venv\Scripts\python.exe -m src.gan.splits --protocol both     # data/splits/icbhi/<protocol>_val15_seed42/
.venv\Scripts\python.exe -m src.gan.analysis --protocol strict # imbalance_report.json
```

## 5. Model

Conditional WaveGAN with WGAN-GP and a projection critic (`src/gan/models.py`). The output is
the full 128000-sample (8 s @ 16 kHz) waveform. Default widths are reduced for 4 GB:
G `[256,128,64,32,16]` (4.84 M parameters), D `[16,32,64,128,256]` (1.25 M parameters).

Measured with `python -m src.gan.memprobe` (one step = 5 critic updates with gradient penalty
+ 1 generator update, random tensors):

| widths | batch | peak alloc / reserved (MB) | est. s per step |
|---|---|---|---|
| reduced | 2 | 221 / 298 | 0.40 |
| reduced | 4 | 367 / 536 | 0.63 |
| reduced | 8 | 690 / 914 | 1.18 |
| reduced | 16 | 1340 / 1722 | 2.27 |
| 2x reduced | 2 / 4 / 8 | 669 / 807 / 2463 alloc | 0.78 / 1.42 / 2.68 |

## 6. Training, resume and generation

```powershell
.venv\Scripts\python.exe -m src.gan.train --run-name icbhi_strict_b2
.venv\Scripts\python.exe -m src.gan.train --run-name icbhi_strict_b2 --resume auto
.venv\Scripts\python.exe -m src.gan.generate --checkpoint checkpoints/gan/<run>/last.pt --counts Crackle=100 Wheeze=100 Both=100
```
Resume restores models, EMA generator, optimisers, the sampler stream and all RNG states, and
refuses a checkpoint trained on a different split or model config.

Synthetic manifests (`data/synthetic/icbhi/cycle/<run>_s<step>_seed<seed>/`) use the real
manifest columns plus provenance: `synthetic=True`, **`patient_id` null**, unique
`sample_id = syn-icbhi-<run>-s<step>-<class>-<seed>-<index>`, `generator_run`,
`generator_step`, `generator_checkpoint_sha256`, `generator_config_hash`, `data_protocol`,
`data_fingerprint_sha`, `gen_seed`, `latent_index`, `created_utc`. Split is always `train`.

## 7. Leakage safeguards

* The GAN reads only `manifest_train.csv`; `assert_training_only` rejects test, validation,
  synthetic or test-folder rows (and, under `strict`, test patients) before training starts.
* Synthetic samples have null `patient_id`, so they can never join a patient-wise split group.
* Datasets, processed arrays, splits, checkpoints, runs and generated audio are git-ignored
  (`data/**`, `checkpoints/`, `runs/`, `*.npy`, `*.wav`, `*.pt`).
