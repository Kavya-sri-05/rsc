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