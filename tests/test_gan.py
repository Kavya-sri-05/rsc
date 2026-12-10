"""Unit tests for the conditional WaveGAN module (src/gan).

All tests use small random arrays written to a temporary folder - no real recordings or
patient data are needed, and nothing is written inside the project.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from src.gan.dataset import (InfiniteBatchSampler, LeakageError, assert_training_only,  # noqa: E402
                             make_loader)
from src.gan.losses import critic_loss, generator_loss, gradient_penalty  # noqa: E402
from src.gan.models import ConditionalCritic, ConditionalGenerator, PhaseShuffle, build_models  # noqa: E402
from src.gan.splits import build_splits, eligible_training_rows  # noqa: E402
from src.gan.synthetic import SYNTHETIC_COLUMNS, validate_synthetic_manifest  # noqa: E402
from src.gan.utils import load_gan_config  # noqa: E402

CLASSES = ["Normal", "Crackle", "Wheeze", "Both"]
L = 1024                                     # tiny waveform: 16 * 4^3


# ----------------------------------------------------------------------------- fixtures
def tiny_cfg(tmp_path, protocol="strict") -> dict:
    cfg = load_gan_config()                  # the real config file, then shrink it
    cfg["seed"] = 0
    cfg["data"].update(
        processed_root=str(tmp_path / "processed"),
        preprocess_config=str(tmp_path / "preprocess.yaml"),
        splits_dir=str(tmp_path / "splits"), synthetic_root=str(tmp_path / "synthetic"),
        protocol=protocol, val_fraction=0.2, split_seed=7, split_candidates=500,
        sample_len=L, sr=128)
    cfg["model"].update(latent_dim=8, embed_dim=4, g_channels=[16, 8, 4], d_channels=[4, 8, 16],
                        kernel_size=5, init_len=16, upsample=4, phase_shuffle=1)
    cfg["train"].update(batch_size=4, n_critic=2, max_steps=4, log_every=2, sample_every=1000,
                        ckpt_every=2, keep_every=1000, save_audio=False, device="cpu",
                        out_dir=str(tmp_path / "runs"), ckpt_dir=str(tmp_path / "ckpt"))
    cfg["runtime"]["cache_dir"] = str(tmp_path / "cache")
    return cfg


@pytest.fixture()
def fake_data(tmp_path):
    """20 'patients' with random cycles; patients 18 and 19 also appear in the test partition."""
    rng = np.random.default_rng(0)
    root = tmp_path / "processed" / "icbhi" / "cycle"
    (root / "train").mkdir(parents=True)
    rows, split_lines = [], []
    for p in range(100, 120):
        stem = f"{p}_1b1_Al_sc_Meditron"
        split_lines.append(f"{stem}\ttrain")
        for k in range(8):
            lid = (k + p) % 4 if k < 6 else 0
            x = rng.uniform(-1, 1, L).astype(np.float32)
            x /= np.abs(x).max()
            sid = f"{stem}_{k:03d}"
            np.save(root / "train" / f"{sid}.npy", x)
            rows.append({"sample_id": sid, "npy_path": f"icbhi/cycle/train/{sid}.npy",
                         "dataset": "icbhi", "level": "cycle", "split": "train",
                         "source_file": f"{stem}.wav", "start_sec": 0.0, "end_sec": 1.0,
                         "orig_duration_sec": 1.0, "padded": True, "truncated": False,
                         "silent": False, "label_id": lid, "label_name": CLASSES[lid],
                         "crackle": lid % 2, "wheeze": lid // 2, "patient_id": p,
                         "rec_index": "1b1", "chest_loc": "Al", "acq_mode": "sc",
                         "device": "Meditron"})
    for p in (118, 119, 150, 151):           # 118/119 overlap with train, as in real ICBHI
        split_lines.append(f"{p}_2b1_Ar_sc_Meditron\ttest")
    pd.DataFrame(rows).to_csv(root / "manifest_train.csv", index=False)
    raw = tmp_path / "raw" / "ICBHI"
    raw.mkdir(parents=True)
    (raw / "ICBHI_challenge_train_test.txt").write_text("\n".join(split_lines) + "\n")
    (tmp_path / "preprocess.yaml").write_text(yaml.safe_dump(
        {"paths": {"icbhi_dir": str(raw)},
         "icbhi": {"split_file_name": "ICBHI_challenge_train_test.txt"}}))
    return tmp_path


# ----------------------------------------------------------------------------- models
def test_generator_full_size_shape_and_range():
    g = ConditionalGenerator(4)              # default config: 125 * 4^5 = 128000
    x = g(torch.randn(2, g.latent_dim), torch.tensor([1, 3]))
    assert x.shape == (2, 1, 128000)
    assert x.abs().max() <= 1.0


def test_generator_rejects_inconsistent_length():
    with pytest.raises(ValueError):
        ConditionalGenerator(4, init_len=100, sample_len=128000)


def test_critic_full_size_shape_and_conditioning():
    torch.manual_seed(0)
    c = ConditionalCritic(4).eval()
    x = torch.randn(2, 1, 128000)
    out_a = c(x, torch.tensor([0, 0]))
    out_b = c(x, torch.tensor([2, 2]))
    assert out_a.shape == (2,)
    assert not torch.allclose(out_a, out_b)  # projection term makes D depend on the class


def test_phase_shuffle_shape_and_eval_identity():
    ps = PhaseShuffle(2)
    x = torch.randn(3, 4, 50)
    assert ps.train()(x).shape == x.shape
    assert torch.equal(ps.eval()(x), x)


def test_wgan_gp_losses_finite_and_backprop(tmp_path):
    cfg = tiny_cfg(tmp_path)
    g, c = build_models(cfg)
    real = torch.rand(4, 1, L) * 2 - 1
    y = torch.tensor([0, 1, 2, 3])
    fake = g(g.sample_latent(4), y)
    loss, stats = critic_loss(c, real, fake, y, 10.0)
    loss.backward()
    assert all(np.isfinite(v) for v in stats.values())
    assert all(p.grad is not None for p in c.parameters())
    assert gradient_penalty(c, real, fake, y).item() >= 0
    gp, gnorm = gradient_penalty(c, real, fake, y, return_norm=True)
    assert gp.item() >= 0 and gnorm.item() > 0
    assert "d_input_grad_norm" in stats
    gl = generator_loss(c, g(g.sample_latent(4), y), y)
    gl.backward()
    assert all(p.grad is not None for p in g.parameters())


# ----------------------------------------------------------------------------- splits
def test_strict_split_patient_disjoint_and_reproducible(fake_data):
    cfg = tiny_cfg(fake_data, "strict")
    s1 = build_splits(cfg)
    tr = pd.read_csv(fake_data / "splits" / "strict_val20_seed7" / "gan_train.csv")
    va = pd.read_csv(fake_data / "splits" / "strict_val20_seed7" / "val.csv")
    ex = pd.read_csv(fake_data / "splits" / "strict_val20_seed7" / "excluded.csv")
    assert set(ex.patient_id) == {118, 119}
    test_p = {118, 119, 150, 151}
    assert not (set(tr.patient_id) & set(va.patient_id))
    assert not ((set(tr.patient_id) | set(va.patient_id)) & test_p)
    assert set(va.label_name) == set(CLASSES) and set(tr.label_name) == set(CLASSES)
    assert len(tr) + len(va) + len(ex) == 160
    assert s1["n_patients"]["val"] == round(0.2 * 18)
    s2 = build_splits(cfg, write=False)
    assert s1["search"] == s2["search"]      # same seed -> same split


def test_official_split_keeps_overlap_patients(fake_data):
    s = build_splits(tiny_cfg(fake_data, "official"))
    assert s["n_rows"]["excluded"] == 0
    assert s["checks"]["train_val_patient_overlap"] == 0
    assert s["checks"]["train_test_patient_overlap"] + s["checks"]["val_test_patient_overlap"] >= 1


def test_eligible_rows_rejects_test_rows():
    df = pd.DataFrame({"split": ["train", "test"], "patient_id": [1, 2]})
    with pytest.raises(ValueError):
        eligible_training_rows(df, "strict", set())


# ----------------------------------------------------------------------------- leakage guards
def _rows(**over):
    base = {"split": "train", "patient_id": 1, "npy_path": "icbhi/cycle/train/a.npy",
            "label_name": "Normal"}
    return pd.DataFrame([{**base, **over}])


@pytest.mark.parametrize("bad, kwargs", [
    ({"split": "test"}, {}),
    ({"npy_path": "icbhi/cycle/test/a.npy"}, {}),
    ({"synthetic": True}, {}),
    ({}, {"val_patients": {"1"}}),
    ({}, {"test_patients": {"1"}}),
])
def test_assert_training_only_blocks_leakage(bad, kwargs):
    with pytest.raises(LeakageError):
        assert_training_only(_rows(**bad), **kwargs)
    assert_training_only(_rows())            # clean row passes


# ----------------------------------------------------------------------------- data pipeline
def test_loader_shapes_and_balanced_sampling(fake_data):
    cfg = tiny_cfg(fake_data)
    build_splits(cfg)
    tr = pd.read_csv(fake_data / "splits" / "strict_val20_seed7" / "gan_train.csv")
    loader, sampler = make_loader(tr, fake_data / "processed", CLASSES, L, 8, True, 0)
    x, y = next(iter(loader))
    assert x.shape == (8, 1, L) and x.dtype == torch.float32 and y.dtype == torch.int64
    idx = np.concatenate([sampler.next_batch() for _ in range(500)])
    drawn = np.bincount(sampler.labels[idx], minlength=4)
    assert drawn.min() / drawn.max() > 0.85  # roughly uniform over classes


def test_sampler_state_roundtrip():
    s = InfiniteBatchSampler(np.array([0, 0, 0, 1, 2, 3]), 4, 4, True, seed=3)
    s.next_batch()
    st = copy.deepcopy(s.state_dict())
    a = [s.next_batch() for _ in range(3)]
    s.load_state_dict(st)
    assert a == [s.next_batch() for _ in range(3)]


# ----------------------------------------------------------------------------- training / resume
def test_train_resume_matches_uninterrupted(fake_data):
    from src.gan.train import train
    cfg = tiny_cfg(fake_data)
    build_splits(cfg)

    full = copy.deepcopy(cfg); full["train"]["max_steps"] = 4
    train(full, "full")
    part = copy.deepcopy(cfg); part["train"]["max_steps"] = 2
    train(part, "resumed")
    train(full, "resumed", resume="auto")

    a = torch.load(fake_data / "ckpt" / "full" / "last.pt", weights_only=False)
    b = torch.load(fake_data / "ckpt" / "resumed" / "last.pt", weights_only=False)
    assert a["step"] == b["step"] == 4
    for k in a["generator"]:
        assert torch.allclose(a["generator"][k], b["generator"][k], atol=1e-6), k
    log = pd.read_csv(fake_data / "runs" / "resumed" / "train_log.csv")
    assert log["step"].tolist() == [2, 4]


def test_resume_refuses_different_data(fake_data):
    from src.gan.train import train
    cfg = tiny_cfg(fake_data)
    build_splits(cfg)
    cfg["train"]["max_steps"] = 2
    train(cfg, "r")
    other = copy.deepcopy(cfg); other["data"]["split_seed"] = 8; other["train"]["max_steps"] = 4
    build_splits(other)
    with pytest.raises(RuntimeError):
        train(other, "r", resume="auto")


# ----------------------------------------------------------------------------- synthetic output
def test_generate_manifest_provenance(fake_data):
    from src.gan.generate import generate
    from src.gan.train import train
    cfg = tiny_cfg(fake_data)
    build_splits(cfg)
    cfg["train"]["max_steps"] = 2
    train(cfg, "gen")
    out = generate(fake_data / "ckpt" / "gen" / "last.pt", {"Crackle": 3, "Both": 2}, seed=5,
                   out_root=fake_data / "synthetic", batch_size=2, device="cpu")
    df = pd.read_csv(out / "manifest_train_synthetic.csv")
    validate_synthetic_manifest(df)
    assert len(df) == 5 and df["patient_id"].isna().all() and df["sample_id"].is_unique
    assert df["synthetic"].all() and (df["split"] == "train").all()
    assert set(df["label_name"]) == {"Crackle", "Both"}
    assert df.loc[df.label_name == "Both", ["crackle", "wheeze"]].eq(1).all().all()
    for p in df["npy_path"]:
        x = np.load(out / p)
        assert x.shape == (L,) and np.isclose(np.abs(x).max(), 1.0)
    with pytest.raises(FileExistsError):     # never silently overwrite a synthetic set
        generate(fake_data / "ckpt" / "gen" / "last.pt", {"Crackle": 1}, seed=5,
                 out_root=fake_data / "synthetic", device="cpu")


def test_validate_synthetic_rejects_patient_id():
    df = pd.DataFrame([{c: None for c in SYNTHETIC_COLUMNS}], dtype=object)
    df.loc[0, ["synthetic", "split", "sample_id", "generator_run",
               "generator_checkpoint_sha256", "patient_id"]] = [True, "train", "s", "r", "h", 101]
    with pytest.raises(ValueError):
        validate_synthetic_manifest(df)


# ----------------------------------------------------------------------------- improvement options
def _tiny_g(**kw):
    return ConditionalGenerator(4, 8, 4, (16, 8, 4), 5, 16, 4, L, **kw)


@pytest.mark.parametrize("kw", [{"upsample_mode": "linear"}, {"cond": "film"},
                                {"post_filter": 33}, {"upsample_mode": "linear", "cond": "film"}])
def test_generator_variants_shape_and_range(kw):
    g = _tiny_g(**kw)
    x = g(torch.randn(3, 8), torch.tensor([0, 2, 3]))
    assert x.shape == (3, 1, L) and x.abs().max() <= 1.0
    x.mean().backward()
    assert all(p.grad is not None for p in g.parameters())


def test_film_and_post_filter_start_identical_to_original():
    torch.manual_seed(0)
    base = _tiny_g()
    z, y = torch.randn(2, 8), torch.tensor([1, 3])
    for kw in ({"cond": "film"}, {"post_filter": 33}):
        var = _tiny_g(**kw)
        missing, unexpected = var.load_state_dict(base.state_dict(), strict=False)
        assert not unexpected and all(k.startswith(("film", "post")) for k in missing)
        assert torch.allclose(var(z, y), base(z, y), atol=1e-6), kw


def test_film_makes_class_change_output_after_update():
    g = _tiny_g(cond="film")
    with torch.no_grad():
        for lin in g.film:
            lin.bias.normal_()
            lin.weight.normal_()
    z = torch.randn(1, 8).repeat(2, 1)
    out = g(z, torch.tensor([0, 1]))
    assert not torch.allclose(out[0], out[1])


def test_critic_mean_pool_shape_and_feature_dim():
    c = ConditionalCritic(4, (4, 8, 16), 5, 4, 1, L, pool="mean")
    assert c.feat_dim == 16
    assert c(torch.randn(3, 1, L), torch.tensor([0, 1, 2])).shape == (3,)


def test_invalid_options_rejected():
    with pytest.raises(ValueError):
        _tiny_g(upsample_mode="cubic")
    with pytest.raises(ValueError):
        _tiny_g(post_filter=32)
    with pytest.raises(ValueError):
        ConditionalCritic(4, (4, 8, 16), 5, 4, 1, L, pool="max")


def test_default_config_keeps_original_parameter_names(tmp_path):
    cfg = tiny_cfg(tmp_path)
    g, c = build_models(cfg)
    assert not any(k.startswith(("film", "post")) for k in g.state_dict())
    assert c.pool == "flatten"


def test_ema_warmup_schedule():
    from src.gan.train import ema_decay_at
    assert ema_decay_at(0, 0.999, False) == 0.999
    assert ema_decay_at(0, 0.999, True) == pytest.approx(0.1)
    assert ema_decay_at(90, 0.999, True) == pytest.approx(0.91)
    assert ema_decay_at(100000, 0.999, True) == 0.999


# ----------------------------------------------------------------------------- evaluation helpers
def test_temporal_descriptors_detect_periodicity():
    from src.gan.evaluate import temporal_descriptors
    sr, n = 16000, 128000
    t = np.arange(n) / sr
    rng = np.random.default_rng(0)
    periodic = (rng.standard_normal(n) * (0.55 + 0.45 * np.sin(2 * np.pi * t / 2.0))).astype(np.float32)
    flat = rng.standard_normal(n).astype(np.float32)
    p, f = temporal_descriptors(periodic, sr), temporal_descriptors(flat, sr)
    assert p["env_periodicity"] > 0.5 > f["env_periodicity"]
    assert p["env_modulation"] > f["env_modulation"]


def test_frechet_distance_basic():
    from src.gan.evaluate import frechet_distance
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((400, 8)), rng.standard_normal((400, 8))
    assert frechet_distance(a, b) < 0.5
    assert frechet_distance(a, b + 3.0) > 60


def test_classification_metrics_values():
    from src.gan.diag_cnn import classification_metrics
    m = classification_metrics(np.array([0, 0, 1, 1, 2, 3]), np.array([0, 1, 1, 1, 2, 0]), CLASSES)
    assert m["per_class_recall"] == {"Normal": 0.5, "Crackle": 1.0, "Wheeze": 1.0, "Both": 0.0}
    assert m["balanced_accuracy"] == pytest.approx(0.625)


def test_diag_cnn_forward_and_embedding_shapes():
    from src.gan.diag_cnn import DiagnosticClassifier, build_cnn, build_logmel
    model = build_cnn(4)
    lm = build_logmel(16000)
    mel = lm(torch.randn(2, 16000))
    model.mel_mean = mel.mean(dim=(0, 3), keepdim=True)
    model.mel_std = mel.std(dim=(0, 3), keepdim=True) + 1e-5
    clf = DiagnosticClassifier(model, lm, CLASSES, torch.device("cpu"))
    p = clf.predict_proba(np.random.default_rng(0).standard_normal((3, 16000)))
    assert p.shape == (3, 4) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert clf.embed(np.zeros((2, 16000))).shape == (2, 64)


def test_tonal_excess_detects_stationary_lines():
    from src.gan.evaluate import tonal_excess_db
    rng = np.random.default_rng(0)
    t = np.arange(128000) / 16000
    noise = rng.standard_normal(128000)
    banded = noise + 3 * sum(np.sin(2 * np.pi * f * t) for f in (500, 1500, 3000))
    assert tonal_excess_db(banded) > tonal_excess_db(noise) + 10


# ----------------------------------------------------------------------------- auxiliary classifier
def _tiny_c(**kw):
    return ConditionalCritic(4, (4, 8, 16), 5, 4, 1, L, **kw)


def test_aux_head_shapes_and_default_off():
    c = _tiny_c(aux_head=True)
    score, logits = c.forward_with_aux(torch.randn(3, 1, L), torch.tensor([0, 1, 2]))
    assert score.shape == (3,) and logits.shape == (3, 4)
    plain = _tiny_c()
    assert not plain.has_aux and not any(k.startswith("aux") for k in plain.state_dict())
    with pytest.raises(RuntimeError):
        plain.forward_with_aux(torch.randn(1, 1, L), torch.tensor([0]))
    # head is extra: the original critic weights load into the aux critic unchanged
    missing, unexpected = c.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and set(missing) == {"aux.weight", "aux.bias"}


def test_critic_aux_term_uses_real_samples_only():
    torch.manual_seed(0)
    c = _tiny_c(aux_head=True).eval()            # eval: phase shuffle off -> deterministic
    real, fake = torch.randn(4, 1, L), torch.randn(4, 1, L)
    y = torch.tensor([0, 1, 2, 3])
    loss, stats = critic_loss(c, real, fake, y, 10.0, aux_weight=1.0)
    loss.backward()
    g_full = c.aux.weight.grad.clone()
    c.zero_grad()
    torch.nn.functional.cross_entropy(c.forward_with_aux(real, y)[1], y).backward()
    assert torch.allclose(g_full, c.aux.weight.grad, atol=1e-6)   # fakes do not train the head
    assert {"aux_real_ce", "aux_real_acc"} <= set(stats)


def test_generator_receives_class_gradient_through_fakes():
    from src.gan.losses import generator_loss_aux
    torch.manual_seed(0)
    g, c = _tiny_g(), _tiny_c(aux_head=True)
    c.requires_grad_(False)                       # critic frozen during the G step
    y = torch.tensor([0, 1, 2, 3])
    fake = g(torch.randn(4, 8), y)
    loss, stats = generator_loss_aux(c, fake, y, aux_weight=1.0)
    loss.backward()
    assert all(p.grad is not None for p in g.parameters())
    assert all(p.grad is None for p in c.parameters())
    # the CE term alone carries a non-zero gradient into the generator
    g.zero_grad()
    fake = g(torch.randn(4, 8), y)
    torch.nn.functional.cross_entropy(c.forward_with_aux(fake, y)[1], y).backward()
    assert sum(p.grad.abs().sum() for p in g.parameters()) > 0
    assert {"g_adv", "aux_fake_ce", "aux_fake_acc"} <= set(stats)


def test_train_with_aux_logs_and_resumes_exactly(fake_data):
    from src.gan.train import train
    cfg = tiny_cfg(fake_data)
    cfg["model"]["aux_head"] = True
    cfg["train"].update(aux_weight=1.0, lr_d=5e-5, ema_warmup=True)
    build_splits(cfg)
    full = copy.deepcopy(cfg); full["train"]["max_steps"] = 4
    train(full, "aux_full")
    part = copy.deepcopy(cfg); part["train"]["max_steps"] = 2
    train(part, "aux_res")
    train(full, "aux_res", resume="auto")
    a = torch.load(fake_data / "ckpt" / "aux_full" / "last.pt", weights_only=False)
    b = torch.load(fake_data / "ckpt" / "aux_res" / "last.pt", weights_only=False)
    for part_name in ("generator", "critic", "generator_ema"):
        for k in a[part_name]:
            assert torch.allclose(a[part_name][k], b[part_name][k], atol=1e-6), (part_name, k)
    assert "aux.weight" in a["critic"]
    log = pd.read_csv(fake_data / "runs" / "aux_res" / "train_log.csv")
    assert {"aux_real_acc", "aux_fake_acc", "g_adv"} <= set(log.columns)
    assert np.isfinite(log.select_dtypes("number").to_numpy()).all()


def test_aux_enabled_with_zero_weight_rejected(fake_data):
    from src.gan.train import train
    cfg = tiny_cfg(fake_data)
    cfg["model"]["aux_head"] = True
    cfg["train"]["aux_weight"] = 0.0
    build_splits(cfg)
    with pytest.raises(ValueError):
        train(cfg, "bad")


# ----------------------------------------------------------------------------- gradient-balanced aux
def test_grad_balancer_bounds_nan_and_ema():
    from src.gan.losses import GradBalancer
    ref = torch.nn.Parameter(torch.ones(3))
    b = GradBalancer(target_ratio=0.5, w_min=1.0, w_max=100.0, beta=0.5)
    w, info = b.update((ref * 10).sum(), (ref * 1).sum(), ref)      # raw = 0.5*10/1 = 5
    assert w == pytest.approx(5.0) and info["weight_raw"] == pytest.approx(5.0)
    w, _ = b.update((ref * 1e6).sum(), (ref * 1).sum(), ref)         # raw clipped to 100
    assert w == pytest.approx(0.5 * 5 + 0.5 * 100)
    w, _ = b.update((ref * 1e-9).sum(), (ref * 1).sum(), ref)        # raw clipped to w_min
    assert w >= 1.0
    b2 = GradBalancer(w_min=1.0, w_max=50.0)
    w, info = b2.update((ref * float("nan")).sum(), (ref * 1).sum(), ref)   # NaN -> w_max
    assert w == pytest.approx(50.0)
    w, _ = GradBalancer(w_max=50.0).update((ref * 3).sum(), (ref * 0).sum(), ref)  # zero cls grad
    assert np.isfinite(w) and w <= 50.0
    b3 = GradBalancer(); b3.load_state_dict(b.state_dict()); assert b3.weight == b.weight
    with pytest.raises(ValueError):
        GradBalancer(w_min=10.0, w_max=1.0)


def test_train_grad_balanced_logs_and_resumes_exactly(fake_data):
    from src.gan.train import train
    cfg = tiny_cfg(fake_data)
    cfg["model"]["aux_head"] = True
    cfg["train"].update(aux_balance="grad_norm", lr_d=5e-5, ema_warmup=True)
    build_splits(cfg)
    full = copy.deepcopy(cfg); full["train"]["max_steps"] = 4
    train(full, "bal_full")
    part = copy.deepcopy(cfg); part["train"]["max_steps"] = 2
    train(part, "bal_res")
    train(full, "bal_res", resume="auto")
    a = torch.load(fake_data / "ckpt" / "bal_full" / "last.pt", weights_only=False)
    b = torch.load(fake_data / "ckpt" / "bal_res" / "last.pt", weights_only=False)
    for part_name in ("generator", "critic", "generator_ema"):
        for k in a[part_name]:
            assert torch.allclose(a[part_name][k], b[part_name][k], atol=1e-6), (part_name, k)
    assert a["balancers"]["critic"]["weight"] == pytest.approx(b["balancers"]["critic"]["weight"], rel=1e-5)
    log = pd.read_csv(fake_data / "runs" / "bal_res" / "train_log.csv")
    assert {"lambda_d", "lambda_g", "d_ref_grad_adv", "g_ref_grad_cls"} <= set(log.columns)
    assert ((log["lambda_d"] >= 1.0) & (log["lambda_d"] <= 1e4)).all()
    assert np.isfinite(log.select_dtypes("number").to_numpy()).all()


def test_grad_balance_default_off_and_requires_aux(fake_data):
    from src.gan.train import train
    cfg = tiny_cfg(fake_data); build_splits(cfg)
    train(copy.deepcopy(cfg), "plain")
    ck = torch.load(fake_data / "ckpt" / "plain" / "last.pt", weights_only=False)
    assert ck["balancers"] is None
    assert "lambda_d" not in pd.read_csv(fake_data / "runs" / "plain" / "train_log.csv").columns
    bad = copy.deepcopy(cfg); bad["train"]["aux_balance"] = "grad_norm"
    with pytest.raises(ValueError):
        train(bad, "bad_bal")
