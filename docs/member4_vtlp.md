# Module 1 Part 4 — VTLP augmentation (Member 4)

## Scope

Adds a training-only, STFT-domain Vocal Tract Length Perturbation (VTLP)
implementation. It consumes the existing preprocessed 16 kHz mono,
8-second `.npy` files via a training manifest and writes new copies plus
a provenance manifest. Original files and official test manifests are
not modified.

## Relation to Dong et al. (2025)

Section 2.2 (page 3) describes VTLP-Patch Augmentation after resampling,
length fixing and amplitude normalization. It specifies a 16 kHz sample
rate, 8-second target, F_hi=2000 Hz, random alpha, gain lambda, Gaussian
noise eta(t), and STFT/inverse-STFT processing.

The paper does not state numeric ranges for alpha, gain, or noise in the
article. This implementation therefore makes the ranges configurable in
`configs/vtlp.yaml` (alpha 0.90–1.10, gain 0.90–1.10, relative noise
standard deviation 0.001). These are engineering defaults, not values
claimed to be copied from the paper. The piecewise-linear frequency warp
is an STFT-domain implementation inspired by the paper's equations; exact
reproduction should be checked against the authors' released code.

## Files

- `src/augment/vtlp.py`: waveform-level VTLP transform.
- `src/augment/vtlp_generate.py`: training-manifest augmentation CLI.
- `src/augment/vtlp_validate.py`: output integrity/provenance validation.
- `configs/vtlp.yaml`: augmentation parameters.
- `tests/test_vtlp.py`: shape, finite-value, determinism and behavior tests.

## Input manifest contract

The manifest must contain `npy_path`, `split`, and `patient_id`. It may
contain `data_root`; when absent, paths resolve from the repository root.
All rows must have `split=train`. Each audio file must be mono with shape
`(128000,)` at 16 kHz. The input can be the agreed real-only training
manifest. Do not pass validation/test rows or official test data.

## Commands

```bash
python -m pytest -q tests/test_vtlp.py

# ICBHI real-only training samples, small smoke run:
python -m src.augment.vtlp_generate --manifest data/merged/icbhi_real_only.csv --name icbhi_vtlp_smoke --limit 10

# Full ICBHI training-only augmentation:
python -m src.augment.vtlp_generate --manifest data/merged/icbhi_real_only.csv --name icbhi_vtlp_v1

# Validate:
python -m src.augment.vtlp_validate --manifest data/augmented/icbhi_vtlp_v1/manifest_train_vtlp.csv

# Repeat for SPRSound using the team's agreed real-only event/record
# training manifest:
python -m src.augment.vtlp_generate --manifest <SPRSOUND_TRAIN_MANIFEST.csv> --name sprsound_event_vtlp
```

## Output

`data/augmented/<name>/` contains VTLP `.npy` copies and
`manifest_train_vtlp.csv`. The manifest retains the source labels and
patient metadata and adds `augmented`, `parent_sample_id`, `aug_ops`,
`aug_vtlp_alpha`, `aug_gain`, `aug_noise_std`, and `aug_f_hi_hz`.

## Downstream integration

Keep three streams independently traceable: original real training data,
Member 3 waveform-augmented data, and Member 4 VTLP copies. Combine their
training manifests only in the downstream training loader after checking
schema compatibility and patient-wise split policy. Validation and test
data remain original and unaugmented. Do not overwrite the original
`manifest_train.csv` or Member 3's augmentation output.
