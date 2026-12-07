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
