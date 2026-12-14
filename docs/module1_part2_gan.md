# Module 1 Part 2: Conditional WaveGAN for minority-class waveform synthesis (ICBHI)

> Superseded as the module's final approach by the conditional spectrogram GAN (`docs/module1_part2_specgan.md`); this document is kept as the record of the waveform-GAN baseline and its negative result.

Status: **experiments completed; negative result.**
- The data pipeline, model, resumable training, evaluation and tests are implemented.
- Controlled 500-step comparisons (§8) and a gradient-balanced auxiliary-classifier run (§11) were
  trained and evaluated with a frozen diagnostic CNN (real validation balanced accuracy 0.46).
- **No configuration showed reproducible class conditioning.** Most runs assign every synthetic
  clip to one class (balanced accuracy 0.25). The single exception (0.36) did not replicate, and the
  auxiliary-classifier run failed its pre-registered gate at 200 steps.
- Audio quality is also far from real: low envelope periodicity, energy concentrated at low
  frequencies, and tonal artefacts.
- All runs are short (≤ 500 steps), mostly single-seed, and run-to-run variability is large.
- No synthetic audio from this model is approved for training, and no downstream classification
  experiment has been run.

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

## 8. Controlled 500-step comparisons (strict protocol, seed 42, batch 8)

All runs start from fresh weights and change one factor relative to the original pilot
(`configs/gan_experiments.yaml`). All were re-evaluated with the same final evaluator
(`eval_s0000500_<gen>_final/`, evaluation seed 123, 64 synthetic and up to 64 real clips per class;
real reference = GAN-train and validation only). Full table: `runs/gan/consolidated_500_final.csv`.

Diagnostic CNN (`src/gan/diag_cnn.py`, evaluation only, not the project classifier): trained on
real GAN-train, fixed 30-epoch recipe, real validation balanced accuracy 0.461 / macro-F1 0.457
(per-class recall N 0.56, C 0.46, W 0.55, B 0.27; train 0.846). On the 64-per-class evaluation
subsample it scores 0.443. Synthetic scores must be read against this ceiling.

| Run (raw G) | CNN bal. acc. | label-swap match | div. (CNN) | Frechet (CNN emb.) | env. periodicity | tonal excess dB | final GP / input-grad norm |
|---|---|---|---|---|---|---|---|
| baseline (pilot) | 0.25 | 0.25 | 0.30 | 188 | 0.20 | 14.9 | 28 / 2.5 |
| baseline replicate (+EMA warm-up) | 0.25 | 0.25 | 0.29 | 1073 | 0.14 | 17.7 | 38 / 2.9 |
| critic lr 5e-5 | 0.36 | 0.30 | 0.18 | 35 | 0.44 | 6.2 | 195 / 5.1 |
| critic lr 5e-5 replicate | 0.25 | 0.25 | 0.16 | 44 | 0.40 | 5.0 | 192 / 5.0 |
| critic mean-pool | 0.25 | 0.25 | 0.25 | 71 | 0.20 | 14.3 | 153 / 4.4 |
| FiLM | 0.25 | 0.25 | 0.31 | 168 | 0.15 | 14.7 | 103 / 4.1 |
| linear upsampling | 0.25 | 0.24 | 0.16 | 30 | 0.12 | 2.2 | 65 / 3.5 |
| post-filter 513 | 0.25 | 0.25 | 0.25 | 271 | 0.13 | 11.7 | 26 / 2.5 |
| critic lr 5e-5 + FiLM | 0.25 | 0.25 | 0.24 | 115 | 0.17 | 14.4 | 38 / 2.9 |
| **real reference** | 0.44 (val) | - | 1.00 | 2.5 (val vs train) | 0.62 | 5.8 | - |

Findings (500 steps, single runs unless replicated):
* **No configuration shows reproducible class conditioning.** In every run except one, all
  synthetic clips are assigned to a single class and changing the label for a fixed latent never
  changes the prediction. The one exception (critic lr 5e-5, 0.36) did not replicate (0.25).
* **Run-to-run variability is large**: two runs with identical training differ in Frechet distance
  by more than 5x (GPU non-determinism). Single-run differences in Frechet distance are not reliable.
* Reproduced in two runs: critic lr 5e-5 raises envelope periodicity (0.40-0.44 vs 0.14-0.20) and
  lowers Frechet distance, but leaves the critic less Lipschitz-controlled (input-grad norm ~5),
  lowers output level and diversity, and puts most energy below ~50 Hz (median spectral
  centroid 27-29 Hz vs 214 Hz real).
* Linear upsampling removed the stationary tonal lines (2.2 dB vs 14.9 dB baseline; real 5.8 dB) in
  its single run; FiLM and the post-filter did not.
* EMA warm-up works mechanically (EMA no longer dominated by initial weights) but EMA outputs of
  strongly oscillating generators can still be near-silent; evaluate raw and EMA generators.
* A FiLM run's 49-minute wall time was caused by two Windows Modern Standby periods (Kernel-Power
  506/507 events) during training, not by FiLM (median step time +13%).
* Not completed (deferred): critic lr 5e-5 + linear upsampling, and + FiLM + linear upsampling.

## 9. Host-memory note

A CUDA PyTorch process on the development laptop commits about 2.2 GB of virtual memory before doing
any work; the page file is on a nearly full system drive and cannot grow. Running training and
evaluation in one long-lived process exhausted the commit limit once. `src/gan/run_experiments.py`
therefore runs every training and evaluation in a separate process and checks free commit and disk
space before each step.

## 10. Auxiliary classification loss (AC-GAN term), 500 steps

Single added factor on the critic-lr-5e-5 + EMA warm-up base: `model.aux_head=true`,
`train.aux_weight=1.0` (head on time-mean-pooled critic features; critic CE on real samples only;
generator CE on generated samples through the frozen critic). Run `aux_lrd5_w1`.

| Run (raw G, 500 steps) | CNN bal. acc. | label swap | diversity | Frechet | periodicity | tonal dB | centroid Hz |
|---|---|---|---|---|---|---|---|
| control: critic lr 5e-5 | 0.36 | 0.30 | 0.18 | 35 | 0.44 | 6.2 | 27 |
| control: replicate | 0.25 | 0.25 | 0.16 | 44 | 0.40 | 5.0 | 29 |
| + auxiliary loss (w = 1.0) | 0.25 | 0.25 | 0.25 | 34 | 0.26 | 5.1 | 50 |

Screening gate (bal. acc >= 0.35, swap >= 0.35, diversity >= 0.15, periodicity >= 0.35): failed.
The critic's auxiliary head stayed at chance on real training batches for all 500 steps
(accuracy 0.24-0.25, CE ~1.42 vs ln 4 = 1.39), while adversarial/gradient-penalty terms were
O(10^2). Class-specific analysis (`src/gan/class_analysis.py`): a device probe trained on real
GAN-train reaches 0.91 balanced accuracy on real validation, but predicts the same device for every
synthetic class (no device shortcut); mean-spectrum class matching is not a valid class test on
ICBHI (real validation vs real train also matches only 1/4 classes); synthetic clips are dominated
by low-frequency content (centroid 21-123 Hz vs 214 Hz real).

## 11. Gradient-balanced auxiliary classification (final bounded experiment)

**Measurement first** (`src/gan/grad_probe.py`, real GAN-train batches, aggregate norms only).
For run `aux_lrd5_w1`, the class-loss gradient was a small and shrinking fraction of the
adversarial gradient:

| state | G params: cls/adv | G output x: cls/adv | critic trunk: cls/Wasserstein |
|---|---|---|---|
| initialisation | 0.065 | - | 0.55 |
| steps 100-500 | 0.0008-0.003 | 0.002-0.006 | 0.002-0.005 |

The adversarial gradients grew by 10^4-10^5 within 100 steps. A fixed weight of 1.0 therefore
leaves the class term practically inert, so the loss values alone (CE ~1.4 vs W-loss ~10^2) did
not misrepresent the imbalance.

**Method** (`losses.GradBalancer`, `train.aux_balance=grad_norm`; default `none` keeps all
earlier behaviour). This follows the adaptive weight of Esser et al. (2021, VQGAN). At a reference
parameter, the class weight is
lambda = clip(0.5 * ||grad adv|| / (||grad cls|| + 1e-8), 1, 1e4), smoothed with an EMA of 0.9
and detached. A NaN or inf ratio maps to the upper bound. The weight state is checkpointed, and
resume is exact (tested).
- Critic reference: the last shared convolution, which feeds both the score and the aux head.
- Generator reference: the output convolution.
- Target ratio 0.5 means the class term contributes half the adversarial gradient magnitude.
  It was set once and not tuned.

**Run** `auxbal_lrd5_gn`: strict protocol, seed 42, batch 8, critic lr 5e-5, EMA warm-up,
200 steps, with checkpoints at 100 and 200. Training took 4 min. All values stayed finite.
- lambda_d: about 6.
- lambda_g: 1.8e3-4.6e3, below the 1e4 cap.
- Gradient penalty: last-50 mean 198, maximum 813.

**Pre-registered gate at 200 steps** (`src/gan/aux_eval.py`). This evaluates the critic's aux head
in eval mode on REAL cycles. It requires balanced accuracy >= 0.35 on all real validation cycles
and on a seeded, stratified 150-per-class GAN-train subsample.

| checkpoint | real val bal. acc. | real val recall N/C/W/B | GAN-train subsample bal. acc. |
|---|---|---|---|
| unbalanced control `aux_lrd5_w1`, step 500 | 0.218 | 0.04/0.00/0.11/0.73 | 0.257 |
| balanced, step 100 | 0.250 | 1.00/0.00/0.00/0.00 | 0.250 |
| balanced, step 200 | 0.251 | 0.00/0.00/0.00/1.00 | 0.253 |

**Result: gate failed; the run was stopped at 200 steps and not extended to 500, as
pre-registered.**
- The aux head predicts a single class for real audio, even when its gradient share is raised by
  about 3 orders of magnitude.
- The generator was therefore optimising class CE against a head that carries no class
  information.
- Sample quality at step 200 (raw G, diagnostic CNN on synthetic audio):
  - balanced accuracy 0.25, label swap 0.25
  - diversity 0.15
  - Frechet distance 44
  - periodicity 0.18
  - spectral centroid 25 Hz vs 214 Hz real
- These are not better than the controls. The comparison is not step-matched: the controls ran
  500 steps.
- Interpretation (hypothesis, untested): the label-free trunk of a WGAN-GP critic, trained for a
  few hundred steps on about 3.4k cycles from 65 patients, does not learn features that separate
  the four ICBHI classes. The log-mel diagnostic CNN does separate them on real validation, so the
  bottleneck is the raw-waveform critic representation, not the labels.
