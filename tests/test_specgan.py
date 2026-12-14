"""Tests for the spectrogram representation and Griffin-Lim reconstruction (src.specgan)."""
import math

import numpy as np
import pytest
import torch

from src.specgan.spectral import (GAN_BINS, GAN_FRAMES, SpecConfig, from_gan_tensor, from_logspec,
                                  griffin_lim, istft, reconstruct, stft, to_gan_tensor, to_logspec)

CFG = SpecConfig(n_fft=512, hop=128, length=16000)


def _signal(n=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(CFG.length) / CFG.sr
    x = 0.3 * torch.sin(2 * math.pi * 400 * t) + 0.1 * torch.randn(n, CFG.length, generator=g)
    x[:, ::2000] += 0.8                                    # crackle-like clicks
    return x / x.abs().amax(-1, keepdim=True)


def test_log_transform_bounded_and_invertible():
    x = _signal()
    mag = stft(x, CFG).abs()
    s = to_logspec(mag, CFG)
    assert s.min() >= -1 and s.max() <= 1                  # fixed, data-independent scaling
    back = from_logspec(s, CFG)
    above = mag > CFG.floor
    assert torch.allclose(back[above], mag[above], rtol=1e-4)
    assert torch.allclose(back[~above], torch.full_like(back[~above], CFG.floor), rtol=1e-4)


def test_true_phase_round_trip_is_near_lossless():
    x = _signal()
    X = stft(x, CFG)
    mag = from_logspec(to_logspec(X.abs(), CFG), CFG)
    y = istft(mag * torch.polar(torch.ones_like(mag), X.angle()), CFG)
    snr = 10 * torch.log10((x ** 2).sum() / ((x - y) ** 2).sum())
    assert snr > 80


def test_reconstruction_matches_member1_format_and_is_deterministic():
    x = _signal()
    s = to_logspec(stft(x, CFG).abs(), CFG)
    a, b = reconstruct(s, CFG, n_iter=8, seed=3), reconstruct(s, CFG, n_iter=8, seed=3)
    assert a.shape == (2, CFG.length) and a.dtype == torch.float32
    assert torch.isfinite(a).all() and torch.allclose(a.abs().amax(-1), torch.ones(2))
    assert torch.equal(a, b)


def test_griffin_lim_improves_with_iterations():
    x = _signal(1)
    mag = stft(x, CFG).abs()
    err = [((stft(griffin_lim(mag, CFG, n), CFG).abs() - mag).norm() / mag.norm()).item()
           for n in (1, 32)]
    assert err[1] < err[0]


def test_gan_tensor_shape_and_inverse():
    cfg = SpecConfig(512, 128)                             # full 128000-sample clip
    s = torch.rand(2, cfg.n_bins, cfg.n_frames) * 2 - 1
    g = to_gan_tensor(s)
    assert g.shape == (2, 1, GAN_BINS, GAN_FRAMES) == (2, 1, 256, 1000)
    back = from_gan_tensor(g, cfg)
    assert back.shape == s.shape
    assert torch.equal(back[:, :GAN_BINS, :GAN_FRAMES], s[:, :GAN_BINS, :GAN_FRAMES])
    assert (back[:, GAN_BINS:] == -1).all() and torch.equal(back[:, :, -1], back[:, :, -2])


def test_spec_config_describes_resolution():
    d = SpecConfig(512, 128).describe()
    assert d["window_ms"] == 32 and d["hop_ms"] == 8 and d["bin_hz"] == 31.25
    assert d["shape"] == [257, 1001]


# ============================================================================= GAN (src.specgan)
import copy  # noqa: E402

import pandas as pd  # noqa: E402

from src.gan.splits import build_splits  # noqa: E402
from src.specgan.models import SpecDiscriminator, SpecGenerator, build_models  # noqa: E402
from src.specgan.spectral import gan_to_waveform, waveform_to_gan  # noqa: E402
from src.specgan.train import d_hinge, g_hinge, load_config  # noqa: E402
from tests.test_gan import fake_data, tiny_cfg  # noqa: E402,F401  (fixture reuse)


def spec_tiny_cfg(tmp_path) -> dict:
    """Spectrogram-GAN config on the waveform tests' fake data (L=1024): n_fft 64, hop 16 ->
    GAN tensor 1 x 32 x 64."""
    base = tiny_cfg(tmp_path)
    cfg = load_config()
    cfg["seed"] = 0
    cfg["data"] = base["data"]
    cfg["spec"].update(n_fft=64, hop=16, gl_iters=4)
    cfg["model"].update(latent_dim=8, embed_dim=8, g_channels=[16, 8, 4], d_channels=[4, 8, 16])
    cfg["train"].update(batch_size=4, n_critic=2, max_steps=4, log_every=2, sample_every=1000,
                        ckpt_every=2, keep_every=1000, device="cpu", amp="none",
                        out_dir=str(tmp_path / "runs"), ckpt_dir=str(tmp_path / "ckpt"))
    cfg["runtime"]["cache_dir"] = str(tmp_path / "cache")
    return cfg


def test_full_size_generator_and_discriminator_dims():
    cfg = load_config()
    g, d = build_models(cfg)
    assert (g.f0, g.t0) == (4, 16)                    # (4, 16) * 2^6 = (256, 1024) -> crop 1000
    with torch.no_grad():
        x = g.eval()(torch.randn(1, 128), torch.tensor([2]))
        assert x.shape == (1, 1, 256, 1000) and x.abs().max() <= 1
        assert d(x, torch.tensor([2])).shape == (1,)


def test_class_conditioning_changes_g_and_d():
    torch.manual_seed(0)
    g, d = SpecGenerator(4, (32, 64), 8, 8, (16, 8, 4)), SpecDiscriminator(4, (4, 8, 16))
    with torch.no_grad():                            # make the CBN gains class-dependent
        for m in g.modules():
            if hasattr(m, "gain"):
                m.gain.weight.normal_(0, 0.5)
    g.eval()
    z = torch.randn(2, 8)
    a, b = g(z, torch.tensor([0, 0])), g(z, torch.tensor([3, 3]))
    assert not torch.allclose(a, b)
    x = torch.randn(2, 1, 32, 64)
    assert not torch.allclose(d(x, torch.tensor([0, 0])), d(x, torch.tensor([1, 1])))


def test_forward_backward_hinge_all_params_get_finite_grads():
    torch.manual_seed(0)
    g, d = SpecGenerator(4, (32, 64), 8, 8, (16, 8, 4)), SpecDiscriminator(4, (4, 8, 16))
    y = torch.tensor([0, 1, 2, 3])
    real = torch.rand(4, 1, 32, 64) * 2 - 1
    d_hinge(d(real, y), d(g(torch.randn(4, 8), y).detach(), y)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in d.parameters())
    d.zero_grad(); d.requires_grad_(False)
    g_hinge(d(g(torch.randn(4, 8), y), y)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters())
    assert all(p.grad is None for p in d.parameters())


def test_log_mapping_has_no_top_clipping_for_full_scale_signal():
    cfg = SpecConfig(512, 128, length=4096)
    worst = torch.ones(1, cfg.length)                # DC at full scale: |X| = n_fft/2 exactly
    s = to_logspec(stft(worst, cfg).abs(), cfg)
    assert s.max() <= 1 + 1e-6 and s.max() > 0.999
    sine = torch.sin(torch.arange(cfg.length) * 2 * math.pi * 1000 / cfg.sr)[None]
    assert to_logspec(stft(sine, cfg).abs(), cfg).max() < 1


def test_full_length_waveform_gan_round_trip_format():
    cfg = SpecConfig(512, 128)
    x = torch.randn(2, cfg.length) * 0.1
    x = x / x.abs().amax(-1, keepdim=True)
    t = waveform_to_gan(x, cfg)
    assert t.shape == (2, 1, 256, 1000) and t.min() >= -1 and t.max() <= 1
    w = gan_to_waveform(t, cfg, n_iter=2)
    assert w.shape == (2, 128000) and w.dtype == torch.float32 and torch.isfinite(w).all()
    assert torch.allclose(w.abs().amax(-1), torch.ones(2))
    with pytest.raises(ValueError):
        gan_to_waveform(t[:, :, :128], cfg)          # wrong tensor size is rejected


def test_specgan_train_resumes_exactly(fake_data):
    from src.specgan.train import train
    cfg = spec_tiny_cfg(fake_data); build_splits(cfg)
    full = copy.deepcopy(cfg); full["train"]["max_steps"] = 4
    train(full, "sg_full")
    part = copy.deepcopy(cfg); part["train"]["max_steps"] = 2
    train(part, "sg_res")
    train(full, "sg_res", resume="auto")
    a = torch.load(fake_data / "ckpt" / "sg_full" / "last.pt", weights_only=False)
    b = torch.load(fake_data / "ckpt" / "sg_res" / "last.pt", weights_only=False)
    for k in ("generator", "discriminator", "generator_ema"):
        for n in a[k]:
            assert torch.allclose(a[k][n].float(), b[k][n].float(), atol=1e-6), (k, n)
    log = pd.read_csv(fake_data / "runs" / "sg_res" / "train_log.csv")
    assert list(log["step"]) == [2, 4] and np.isfinite(log.select_dtypes("number").to_numpy()).all()
    bad = copy.deepcopy(full); bad["spec"]["hop"] = 8
    with pytest.raises(RuntimeError):
        train(bad, "sg_res", resume="auto")          # different spectrogram config


def test_specgan_generate_manifest_and_contract(fake_data):
    from src.gan.synthetic import validate_synthetic_manifest
    from src.specgan.contract_check import check
    from src.specgan.generate import generate
    from src.specgan.train import train
    cfg = spec_tiny_cfg(fake_data); build_splits(cfg)
    train(cfg, "sg_gen")
    out = generate(fake_data / "ckpt" / "sg_gen" / "last.pt", {"Crackle": 3, "Both": 2}, seed=5,
                   out_root=fake_data / "syn", device="cpu")
    df = pd.read_csv(out / "manifest_train_synthetic.csv")
    validate_synthetic_manifest(df)
    assert len(df) == 5 and df["patient_id"].isna().all() and df["sample_id"].is_unique
    assert set(df["split"]) == {"train"} and (df["generator_kind"] == "specgan_griffinlim").all()
    x = np.load(out / df["npy_path"].iloc[0])
    assert x.shape == (1024,) and x.dtype == np.float32 and abs(np.abs(x).max() - 1) < 1e-6
    with pytest.raises(FileExistsError):
        generate(fake_data / "ckpt" / "sg_gen" / "last.pt", {"Crackle": 1}, seed=5,
                 out_root=fake_data / "syn", device="cpu")
    # downstream contract at the real size (random full-length cycles, written like generate)
    big = fake_data / "big"; (big / "train").mkdir(parents=True)
    df2 = df.head(2).copy()
    rng = np.random.default_rng(0)
    for p in df2["npy_path"]:
        w = rng.standard_normal(128000).astype(np.float32); np.save(big / p, w / np.abs(w).max())
    df2.to_csv(big / "manifest_train_synthetic.csv", index=False)
    real = rng.standard_normal(128000).astype(np.float32); real /= np.abs(real).max()
    res = check(big, real, ["Normal", "Crackle", "Wheeze", "Both"])
    assert res["all_ok"] and res["waveform_format_violations"] == 0


# ============================================================================= integration
def _syn_dir(tmp, name, classes, n=2, dataset="icbhi", label_columns=None):
    from src.gan.synthetic import make_rows, synthetic_sample_id
    d = tmp / name; (d / "train").mkdir(parents=True)
    rows = []
    order = ["Normal", "Crackle", "Wheeze", "Both"] if dataset == "icbhi" else list(classes)
    for c in classes:
        ci = order.index(c)
        paths = []
        for i in range(n):
            rel = f"train/{synthetic_sample_id('r', 1, c, 0, i, dataset)}.npy"
            np.save(d / rel, np.ones(8, np.float32)); paths.append(rel)
        rows += make_rows(run="r", step=1, label_name=c, label_id=ci, seed=0, indices=list(range(n)),
                          npy_paths=paths, silent=[False] * n, ckpt_sha="x", config_hash="h",
                          protocol="strict", data_fp={"a": 1}, duration_sec=8.0, dataset=dataset,
                          label_columns=None if label_columns is None else label_columns[c])
    pd.DataFrame(rows).to_csv(d / "manifest_train_synthetic.csv", index=False)
    return d


def test_merge_training_manifest_is_leakage_safe(tmp_path):
    from src.specgan.integration import merge_training_manifest, summary
    classes = ["Normal", "Crackle", "Wheeze", "Both"]
    real = pd.DataFrame({"sample_id": ["a", "b"], "npy_path": ["x.npy", "y.npy"], "split": ["train"] * 2,
                         "label_id": [0, 1], "label_name": ["Normal", "Crackle"], "patient_id": [101, 102]})
    d = _syn_dir(tmp_path, "s1", ["Crackle", "Both"])           # no quality_status -> unvalidated
    # default: unvalidated synthetic rows are excluded; real-only path works with no dirs
    for dirs in ([d], []):
        safe = merge_training_manifest(real, tmp_path / "real", dirs, classes, {"999"})
        assert summary(safe)["n_synthetic"] == 0 and summary(safe)["n_real"] == 2
        assert not safe["synthetic"].astype(bool).any()
    assert summary(merge_training_manifest(real, tmp_path, [d], classes, {"999"}))[
        "n_unvalidated_synthetic_seen"] == 4
    v = tmp_path / "s2"; v.mkdir()                               # a validated manifest is merged
    m = pd.read_csv(d / "manifest_train_synthetic.csv"); m["quality_status"] = "validated"
    m.to_csv(v / "manifest_train_synthetic.csv", index=False)
    assert summary(merge_training_manifest(real, tmp_path, [v], classes, {"999"}))["n_synthetic"] == 4
    out = merge_training_manifest(real, tmp_path / "real", [d], classes, forbidden_patients={"999"},
                                  max_synthetic_per_class={"Crackle": 1}, include_unvalidated=True)
    s = summary(out)
    assert s["n_real"] == 2 and s["synthetic_per_class"] == {"Crackle": 1, "Both": 2}
    assert out.loc[~out["synthetic"].astype(bool), "patient_id"].notna().all()
    assert out.loc[out["synthetic"].astype(bool), "patient_id"].isna().all()
    assert out["data_root"].nunique() == 2
    with pytest.raises(ValueError):                       # validation/test patient in "real"
        merge_training_manifest(real, tmp_path, [d], classes, forbidden_patients={"101"})
    with pytest.raises(ValueError):                       # duplicate synthetic directory
        merge_training_manifest(real, tmp_path, [d, d], classes, forbidden_patients=set(), include_unvalidated=True)
    with pytest.raises(ValueError):                       # class order mismatch
        merge_training_manifest(real, tmp_path, [d], ["Normal", "Both", "Wheeze", "Crackle"], set(), include_unvalidated=True)


def test_synthetic_rows_icbhi_unchanged_and_sprsound_supported(tmp_path):
    from src.gan.synthetic import make_rows, synthetic_sample_id, validate_synthetic_manifest
    assert synthetic_sample_id("r", 5, "Crackle", 1, 2) == "syn-icbhi-r-s5-crackle-1-000002"
    kw = dict(run="r", step=1, seed=0, indices=[0], npy_paths=["p.npy"], silent=[False], ckpt_sha="x",
              config_hash="h", protocol="strict", data_fp={}, duration_sec=8.0)
    icb = make_rows(label_name="Both", label_id=3, **kw)[0]
    assert (icb["crackle"], icb["wheeze"], icb["dataset"]) == (1, 1, "icbhi")
    spr = make_rows(label_name="Wheeze+Crackle", label_id=6, dataset="sprsound", level="event",
                    label_columns={"label_binary": 1}, **kw)[0]
    assert spr["sample_id"].startswith("syn-sprsound-") and "wheeze_crackle" in spr["sample_id"]
    assert spr["label_binary"] == 1 and "crackle" not in spr and spr["level"] == "event"
    validate_synthetic_manifest(pd.DataFrame([spr]))
    with pytest.raises(ValueError):
        make_rows(label_name="Rhonchi", label_id=1, dataset="sprsound", **kw)   # flags required


def test_chunked_generation_matches_full_batch():
    from src.specgan.evaluate import generate_tensors
    torch.manual_seed(0)
    g = SpecGenerator(4, (32, 64), 8, 8, (16, 8, 4)).eval()
    z, y = torch.randn(6, 8), torch.tensor([0, 1, 2, 3, 0, 1])
    with torch.no_grad():
        assert torch.allclose(generate_tensors(g, z, y, chunk=4), g(z, y), atol=1e-5)
