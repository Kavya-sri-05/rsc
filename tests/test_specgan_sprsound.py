"""SPRSound adaptation of the spectrogram-GAN pipeline, on a fake SPRSound-like layout.

No real SPRSound data is needed. The fake data mimics Member 1's processed output
(<processed>/sprsound/<level>/manifest_<split>.csv, float32 .npy clips) and the raw
BioCAS folder names from configs/preprocess.yaml.
"""
import copy

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.labels import (SPR_EVENT_CLASSES, SPR_RECORD_3CLASS, SPR_RECORD_CLASSES,
                        spr_event_binary, spr_record_3class)
from src.specgan import sprsound
from src.specgan.protocols import build_splits, official_test_patients
from src.gan.utils import project_path
from src.specgan.train import load_config

SPR_CFG = str(project_path("configs/specgan_sprsound.yaml"))

L = 1024
SPLITS = {"train": {"wav_dir": "BioCAS2022/train2022_wav", "json_dir": "BioCAS2022/train2022_json"},
          "test2022": {"wav_dir": "BioCAS2022/test2022_wav", "json_dir": "BioCAS2022/test2022_json"},
          "test2023": {"wav_dir": "BioCAS2023/test2023_wav", "json_dir": "BioCAS2023/test2023_json"}}


def _pid(i):                       # patient 0 has a leading zero, like an ID CSV readers may mangle
    return f"0{4100000 + i}" if i == 0 else str(41000000 + i)


@pytest.fixture()
def fake_spr(tmp_path):
    """24 train patients. Patients 0/1 are also in test2022 (intra-patient set, from the
    processed manifest), patient 2 is in test2023 (raw file names only). 'Stridor' has one
    patient, so it cannot be in validation."""
    rng = np.random.default_rng(0)
    proc = tmp_path / "processed"
    for level in ("event", "record"):
        (proc / "sprsound" / level / "train").mkdir(parents=True)
    ev, rec = [], []
    for i in range(24):
        p = _pid(i)
        stem = f"{p}_5.2_1_p1_{i}"
        for k in range(6):
            lid = 3 if (i == 5 and k == 0) else [0, 1, 2, 4, 5, 6][(i + k) % 6]
            x = rng.uniform(-1, 1, L).astype(np.float32); x /= np.abs(x).max()
            sid = f"{stem}_{k:03d}"
            np.save(proc / "sprsound" / "event" / "train" / f"{sid}.npy", x)
            ev.append({"sample_id": sid, "npy_path": f"sprsound/event/train/{sid}.npy",
                       "dataset": "sprsound", "level": "event", "split": "train",
                       "source_file": f"{stem}.wav", "start_sec": 0.0, "end_sec": 0.5,
                       "orig_duration_sec": 0.5, "padded": True, "truncated": False,
                       "silent": False, "label_id": lid, "label_name": SPR_EVENT_CLASSES[lid],
                       "label_binary": spr_event_binary(lid), "patient_id": p, "age": "5.2",
                       "gender": "1", "location": "p1", "rec_number": str(i)})
        for r in range(2):
            lid = (i + r) % 5
            sid = f"{stem}r{r}"
            np.save(proc / "sprsound" / "record" / "train" / f"{sid}.npy",
                    rng.uniform(-1, 1, L).astype(np.float32))
            rec.append({"sample_id": sid, "npy_path": f"sprsound/record/train/{sid}.npy",
                        "dataset": "sprsound", "level": "record", "split": "train",
                        "source_file": f"{stem}.wav", "start_sec": 0.0, "end_sec": 9.0,
                        "orig_duration_sec": 9.0, "padded": False, "truncated": True,
                        "silent": False, "label_id": lid, "label_name": SPR_RECORD_CLASSES[lid],
                        "label_3class": spr_record_3class(lid), "patient_id": p})
    pd.DataFrame(ev).to_csv(proc / "sprsound" / "event" / "manifest_train.csv", index=False)
    pd.DataFrame(rec).to_csv(proc / "sprsound" / "record" / "manifest_train.csv", index=False)
    # official test sets: only patient IDs are ever read
    pd.DataFrame({"sample_id": ["a", "b", "c"], "split": "test2022", "subset": "intra",
                  "patient_id": [_pid(0), _pid(1), "99999999"]}).to_csv(
        proc / "sprsound" / "event" / "manifest_test2022.csv", index=False)
    raw = tmp_path / "raw" / "SPRSound"
    j = raw / SPLITS["test2023"]["json_dir"]; j.mkdir(parents=True)
    (j / f"{_pid(2)}_6.0_0_p2_1.json").write_text("{}")
    (tmp_path / "preprocess.yaml").write_text(yaml.safe_dump(
        {"paths": {"icbhi_dir": str(tmp_path / "raw" / "ICBHI"), "sprsound_dir": str(raw),
                   "processed_dir": str(proc)},
         "sprsound": {"splits": SPLITS, "levels": ["event", "record"]}}))
    return tmp_path


def spr_cfg(tmp, task="1-2", protocol="strict", extra=()):
    cfg = load_config(SPR_CFG,
                      [f"data.task={task}", f"data.protocol={protocol}",
                       f"data.processed_root={(tmp / 'processed').as_posix()}",
                       f"data.preprocess_config={(tmp / 'preprocess.yaml').as_posix()}",
                       f"data.splits_dir={(tmp / 'splits').as_posix()}", "data.split_candidates=500",
                       "data.val_fraction=0.2", f"data.sample_len={L}", "data.sr=128", *extra])
    cfg["seed"] = 0
    cfg["spec"].update(n_fft=64, hop=16, gl_iters=4)
    cfg["model"].update(latent_dim=8, embed_dim=8, g_channels=[16, 8, 4], d_channels=[4, 8, 16])
    cfg["train"].update(batch_size=4, n_critic=2, max_steps=2, log_every=1, sample_every=1000,
                        ckpt_every=2, keep_every=1000, device="cpu", amp="none",
                        out_dir=str(tmp / "runs"), ckpt_dir=str(tmp / "ckpt"))
    cfg["runtime"]["cache_dir"] = str(tmp / "cache")
    return cfg


# ----------------------------------------------------------------------------- config / tasks
def test_task_must_be_explicit_and_valid():
    with pytest.raises(ValueError, match="explicit classification task"):
        load_config(SPR_CFG)
    with pytest.raises(ValueError, match="Unknown SPRSound task"):
        load_config(SPR_CFG, ["data.task=3-1"])
    with pytest.raises(ValueError, match="disagrees"):
        load_config(SPR_CFG,
                    ["data.task=1-2", "data.classes=[Normal,Crackle,Wheeze,Both]"])


@pytest.mark.parametrize("task,level,classes", [
    ("1-1", "event", ["Normal", "Adventitious"]), ("1-2", "event", SPR_EVENT_CLASSES),
    ("2-1", "record", SPR_RECORD_3CLASS), ("2-2", "record", SPR_RECORD_CLASSES)])
def test_task_resolution_uses_member1_labels(task, level, classes):
    cfg = load_config(SPR_CFG, [f"data.task={task}"])
    d = cfg["data"]
    assert d["classes"] == list(classes) and d["level"] == level
    assert d["manifest_train"] == f"sprsound/{level}/manifest_train.csv"
    assert d["splits_dir"].endswith(f"task{task}")
    assert set(d["synthetic_label_columns"]) == set(classes)
    assert not {"Crackle", "Both"} & set(classes)                # no ICBHI classes leak in
    # no ICBHI artefacts: own output folders, no diagnostic CNN
    assert "sprsound" in cfg["train"]["ckpt_dir"] and cfg["eval"]["diag_cnn_out_dir"] is None
    # idempotent (train.load_config is applied again on checkpoint configs)
    assert sprsound.resolve_config(copy.deepcopy(cfg))["data"] == d


def test_icbhi_config_untouched_by_resolution():
    cfg = load_config()
    assert cfg["data"]["classes"] == ["Normal", "Crackle", "Wheeze", "Both"]
    assert "task" not in cfg["data"] and cfg["data"]["splits_dir"] == "data/splits/icbhi"


# ----------------------------------------------------------------------------- splits
def test_strict_split_is_patient_disjoint_from_all_test_sets(fake_spr):
    cfg = spr_cfg(fake_spr)
    s = build_splits(cfg)
    assert s["dataset"] == "sprsound" and s["task"] == "1-2"
    c = s["checks"]
    assert c["train_val_patient_overlap"] == c["train_test_patient_overlap"] == 0
    assert c["val_test_patient_overlap"] == 0 and c["rows_conserved"]
    # patients 0/1 (processed test2022 manifest) and 2 (raw test2023 file name) removed
    assert s["n_patients"]["excluded"] == 3 and s["n_rows"]["excluded"] == 18
    assert s["test_patient_sources"] == {"manifest_event_test2022": 3, "raw_test2023": 1}
    assert s["val_optional_classes"] == ["Stridor"]               # single-patient class
    assert s["class_counts"]["gan_train"]["Stridor"] == 1
    from src.gan.splits import load_split
    tr, va, _ = load_split(cfg)
    tp = official_test_patients(cfg)
    assert _pid(0) not in tp and sprsound.norm_pid(_pid(0)) in tp
    ids = set(tr["patient_id"].map(sprsound.norm_pid)) | set(va["patient_id"].map(sprsound.norm_pid))
    assert not ids & tp
    assert (tr["npy_path"].str.startswith("sprsound/event/train/")).all()


def test_official_protocol_keeps_intra_patients(fake_spr):
    s = build_splits(spr_cfg(fake_spr, protocol="official"), write=False)
    assert s["n_rows"]["excluded"] == 0 and s["n_rows"]["gan_train"] + s["n_rows"]["val"] == 144


def test_coarse_task_relabels_but_keeps_native_labels(fake_spr):
    cfg = spr_cfg(fake_spr, task="2-1")
    build_splits(cfg)
    from src.gan.splits import load_split
    tr, va, _ = load_split(cfg)
    both = pd.concat([tr, va])
    assert set(both["label_name"]) <= set(SPR_RECORD_3CLASS)
    assert (both["label_id"] == both["label_3class"]).all()
    assert set(both["label_name_native"]) <= set(SPR_RECORD_CLASSES)


def test_strict_refuses_without_test_patient_ids(fake_spr):
    (fake_spr / "processed" / "sprsound" / "event" / "manifest_test2022.csv").unlink()
    (fake_spr / "raw" / "SPRSound" / SPLITS["test2023"]["json_dir"] / f"{_pid(2)}_6.0_0_p2_1.json").unlink()
    with pytest.raises(FileNotFoundError, match="leakage"):
        build_splits(spr_cfg(fake_spr))


def test_missing_dataset_gives_actionable_error(tmp_path):
    (tmp_path / "preprocess.yaml").write_text(yaml.safe_dump({"paths": {"sprsound_dir": "x"}}))
    with pytest.raises(FileNotFoundError, match="src.preprocess --dataset sprsound"):
        build_splits(spr_cfg(tmp_path))


# ----------------------------------------------------------------------------- end to end (tiny)
def test_sprsound_train_generate_merge_pipeline(fake_spr):
    from src.gan.splits import load_split
    from src.gan.synthetic import validate_synthetic_manifest
    from src.specgan.generate import generate
    from src.specgan.integration import merge_training_manifest, summary
    from src.specgan.train import train
    cfg = spr_cfg(fake_spr)
    build_splits(cfg)
    train(cfg, "spr_tiny")
    ck = torch.load(fake_spr / "ckpt" / "spr_tiny" / "last.pt", weights_only=False)
    assert ck["classes"] == SPR_EVENT_CLASSES and ck["config"]["data"]["task"] == "1-2"
    out = generate(fake_spr / "ckpt" / "spr_tiny" / "last.pt", {"Stridor": 2, "Rhonchi": 1},
                   seed=3, out_root=fake_spr / "syn", device="cpu")
    assert out.parent.name == "event" and out.parent.parent.name == "sprsound"
    df = pd.read_csv(out / "manifest_train_synthetic.csv")
    validate_synthetic_manifest(df)
    assert set(df["dataset"]) == {"sprsound"} and df["patient_id"].isna().all()
    assert (df["label_binary"] == 1).all() and (df["quality_status"] == "unvalidated").all()
    assert df["sample_id"].str.startswith("syn-sprsound-").all()
    x = np.load(out / df["npy_path"].iloc[0])
    assert x.shape == (L,) and x.dtype == np.float32 and np.isfinite(x).all()

    tr, va, _ = load_split(cfg)
    forbidden = set(va["patient_id"].astype(str)) | official_test_patients(cfg)
    real_only = merge_training_manifest(tr, fake_spr / "processed", [], cfg["data"]["classes"], forbidden)
    assert summary(real_only)["n_synthetic"] == 0 and len(real_only) == len(tr)
    merged = merge_training_manifest(tr, fake_spr / "processed", [out], cfg["data"]["classes"], forbidden)
    s = summary(merged)
    assert s["n_synthetic"] == 0 and s["n_unvalidated_synthetic_seen"] == 3     # excluded by default
    with pytest.raises(ValueError):                                             # val patients refused
        merge_training_manifest(va, fake_spr / "processed", [], cfg["data"]["classes"], forbidden)


def test_evaluation_refuses_sprsound_without_sprsound_criteria(fake_spr):
    from src.specgan.evaluate import Reference
    cfg = spr_cfg(fake_spr)
    build_splits(cfg)
    with pytest.raises(NotImplementedError, match="SPRSound"):
        Reference(cfg)
