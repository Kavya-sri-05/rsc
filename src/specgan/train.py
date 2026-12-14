"""Resumable conditional spectrogram GAN training (hinge loss, SN projection discriminator).

    python -m src.specgan.train --run-name specgan_pilot --set train.max_steps=1000
    python -m src.specgan.train --run-name specgan_pilot --resume auto

Training data: strict GAN-train cycles only (same split, leakage guard and class-balanced
sampler as src.gan). Waveforms are converted to 1 x 256 x 1000 log-spectrograms on the GPU,
so no new data files are written. One step = n_critic D updates + 1 G update.
Outputs (gitignored): checkpoints/specgan/<run>/, runs/specgan/<run>/.
"""
from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import yaml

from ..gan.train import (_data_fingerprint, _ema_update, _rng_state, _set_rng_state,
                         configure_cache_dirs, ema_decay_at, save_checkpoint)
from ..gan.utils import config_hash, keep_system_awake, load_gan_config, project_path, seed_everything

DEFAULT_CONFIG = "configs/specgan_icbhi.yaml"


def autocast_ctx(amp: str):
    """bf16 autocast for convolutions on CUDA (Ampere+); 'none' = full fp32. Losses, spectral
    transforms, optimiser state and EMA stay in fp32. bf16 has fp32's exponent range, so no
    loss scaling is needed."""
    import contextlib
    import functools
    import torch
    if amp == "none":
        return contextlib.nullcontext
    if amp != "bf16":
        raise ValueError(f"train.amp must be none|bf16, got {amp}")
    return functools.partial(torch.autocast, device_type="cuda", dtype=torch.bfloat16)


def d_hinge(d_real, d_fake):
    import torch.nn.functional as F
    return F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()


def g_hinge(d_fake):
    return -d_fake.mean()


def save_tensor_grid(t, labels, classes, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = t.squeeze(1).float().cpu().numpy()
    fig, axes = plt.subplots(len(x), 1, figsize=(9, 1.5 * len(x)), squeeze=False)
    for i in range(len(x)):
        axes[i, 0].imshow(x[i], origin="lower", aspect="auto", cmap="magma", vmin=-1, vmax=1)
        axes[i, 0].set_ylabel(classes[int(labels[i])], fontsize=7)
        axes[i, 0].set_xticks([]); axes[i, 0].set_yticks([])
    fig.suptitle(title, fontsize=9); fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=70); plt.close(fig)


def train(cfg: dict, run_name: str, resume: str | None = None) -> dict:
    configure_cache_dirs(cfg)
    if cfg.get("runtime", {}).get("prevent_sleep", True):
        keep_system_awake(True)
    import torch

    from ..gan.dataset import assert_training_only, make_loader
    from ..gan.splits import load_split
    from .protocols import official_test_patients
    from .models import build_models, count_params, spec_config
    from .spectral import waveform_to_gan

    d, t = cfg["data"], cfg["train"]
    classes, sample_len, sr = list(d["classes"]), int(d["sample_len"]), int(d["sr"])
    sc = spec_config(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() and t.get("device", "auto") != "cpu"
                          else "cpu")
    torch.backends.cudnn.benchmark = bool(t.get("cudnn_benchmark", True))
    run_dir, ckpt_dir = project_path(t["out_dir"]) / run_name, project_path(t["ckpt_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- data (training only)
    gan_train, val, summary = load_split(cfg)
    test_patients = None
    if summary["protocol"] == "strict":
        test_patients = official_test_patients(cfg)
    assert_training_only(gan_train, set(val["patient_id"].astype(str)), test_patients)
    fingerprint = _data_fingerprint(summary)

    seed_everything(int(cfg["seed"]))
    loader, sampler = make_loader(gan_train, project_path(d["processed_root"]), classes,
                                  sample_len, int(t["batch_size"]), bool(t["balanced_sampling"]),
                                  int(cfg["seed"]), int(t.get("num_workers", 0)))
    it = iter(loader)

    # ---------------------------------------------------------------- models / optimisers
    g, D = build_models(cfg)
    g, D = g.to(device), D.to(device)
    g_ema = copy.deepcopy(g).eval().requires_grad_(False)
    betas = tuple(t["betas"])
    opt_g = torch.optim.Adam(g.parameters(), lr=float(t["lr_g"]), betas=betas)
    opt_d = torch.optim.Adam(D.parameters(), lr=float(t["lr_d"]), betas=betas)

    n_fixed = int(t.get("samples_per_class", 2))
    gen = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]) + 1)
    fixed_y = torch.arange(len(classes)).repeat_interleave(n_fixed)
    fixed_z = torch.randn(len(fixed_y), g.latent_dim, generator=gen)

    step = 0
    if resume:
        ckpt_path = ckpt_dir / "last.pt" if resume == "auto" else Path(resume)
        if ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ck["data_fingerprint"] != fingerprint:
                raise RuntimeError("Checkpoint was trained on a different data split; refusing to resume")
            if ck["model_config"] != cfg["model"] or ck["spec_config"] != cfg["spec"]:
                raise RuntimeError("Model/spectrogram config differs from the checkpoint; refusing to resume")
            g.load_state_dict(ck["generator"]); D.load_state_dict(ck["discriminator"])
            g_ema.load_state_dict(ck["generator_ema"])
            opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
            sampler.load_state_dict(ck["sampler"]); _set_rng_state(ck["rng"])
            fixed_z, fixed_y = ck["fixed_z"], ck["fixed_y"]
            step = int(ck["step"])
            print(f"Resumed from {ckpt_path} at step {step}")
        elif resume != "auto":
            raise FileNotFoundError(ckpt_path)
        else:
            print("No checkpoint found; starting from scratch")
    fixed_z, fixed_y = fixed_z.to(device), fixed_y.to(device)

    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "_run_name": run_name, "_config_hash": config_hash(cfg),
                        "_data_fingerprint": fingerprint}, f, sort_keys=False)

    log_path = run_dir / "train_log.csv"
    fields = ["step", "d_loss", "g_loss", "d_real", "d_fake", "d_acc_real", "d_acc_fake",
              "d_param_grad_norm", "g_param_grad_norm", "fake_mean", "fake_std", "real_mean",
              "real_std", "sec_per_step", "max_mem_alloc_mb", "max_mem_reserved_mb"]
    rows = []
    if log_path.exists():
        with open(log_path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) <= step]
    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"device={device} | G params={count_params(g):,} | D params={count_params(D):,} | "
          f"tensor=1x{g.out_shape[0]}x{g.out_shape[1]} | gan_train={len(gan_train)} cycles | "
          f"protocol={summary['protocol']} | batch={t['batch_size']} n_critic={t['n_critic']}")

    def state() -> dict:
        return {"step": step, "generator": g.state_dict(), "discriminator": D.state_dict(),
                "generator_ema": g_ema.state_dict(), "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(), "sampler": sampler.state_dict(), "rng": _rng_state(),
                "fixed_z": fixed_z.cpu(), "fixed_y": fixed_y.cpu(), "model_config": cfg["model"],
                "spec_config": cfg["spec"], "config": cfg, "config_hash": config_hash(cfg),
                "data_fingerprint": fingerprint, "classes": classes, "sr": sr,
                "sample_len": sample_len, "kind": "specgan", "torch_version": torch.__version__}

    def _grad_norm(module) -> float:
        sq = [p.grad.detach().pow(2).sum() for p in module.parameters() if p.grad is not None]
        return float(torch.stack(sq).sum().sqrt()) if sq else 0.0

    max_steps, n_critic = int(t["max_steps"]), int(t["n_critic"])
    ac = autocast_ctx(str(t.get("amp", "none")) if device.type == "cuda" else "none")
    ema_decay, ema_warmup = float(t["ema_decay"]), bool(t.get("ema_warmup", True))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0, last_log, acc = time.time(), step, {}
    try:
        while step < max_steps:
            g.train(); D.train()
            for _ in range(n_critic):
                wav, y = next(it)
                wav, y = wav.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.no_grad():
                    real = waveform_to_gan(wav.squeeze(1), sc)          # fp32 STFT
                    with ac():
                        fake = g(g.sample_latent(real.size(0), device), y)
                with ac():
                    dr, df = D(real, y).float(), D(fake, y).float()
                loss_d = d_hinge(dr, df)
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                st = {"d_loss": loss_d.item(), "d_real": dr.mean().item(), "d_fake": df.mean().item(),
                      "d_acc_real": (dr > 0).float().mean().item(),
                      "d_acc_fake": (df < 0).float().mean().item(),
                      "d_param_grad_norm": _grad_norm(D),
                      "real_mean": real.mean().item(), "real_std": real.std().item()}
                opt_d.step()
                for k, v in st.items():
                    acc.setdefault(k, []).append(v)

            D.requires_grad_(False)
            with ac():
                fake = g(g.sample_latent(y.size(0), device), y)
                loss_g = g_hinge(D(fake, y).float())
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            gs = {"g_loss": loss_g.item(), "g_param_grad_norm": _grad_norm(g),
                  "fake_mean": fake.float().mean().item(), "fake_std": fake.float().std().item()}
            opt_g.step()
            D.requires_grad_(True)
            _ema_update(g_ema, g, ema_decay_at(step, ema_decay, ema_warmup))
            step += 1
            for k, v in gs.items():
                acc.setdefault(k, []).append(v)
            if not all(np.isfinite(v) for v in (st | gs).values()):
                raise FloatingPointError(f"Non-finite value at step {step}: {st | gs}")

            if step % int(t["log_every"]) == 0 or step == max_steps:
                dt = (time.time() - t0) / max(step - last_log, 1)
                t0, last_log = time.time(), step
                mem = (torch.cuda.max_memory_allocated() / 2**20,
                       torch.cuda.max_memory_reserved() / 2**20) if device.type == "cuda" else (0, 0)
                row = {"step": step, **{k: round(float(np.mean(v)), 5) for k, v in acc.items()},
                       "sec_per_step": round(dt, 4), "max_mem_alloc_mb": round(mem[0], 1),
                       "max_mem_reserved_mb": round(mem[1], 1)}
                acc = {}
                with open(log_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=fields).writerow(row)
                print(" | ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            if step % int(t["sample_every"]) == 0 or step == max_steps:
                with torch.no_grad():
                    s = g_ema(fixed_z, fixed_y).float()
                save_tensor_grid(s, fixed_y, classes, run_dir / "samples" / f"step_{step:07d}.png",
                                 f"G_ema log-spectrograms (0-8 kHz), step {step}")
            if step % int(t["ckpt_every"]) == 0 or step == max_steps:
                save_checkpoint(ckpt_dir / "last.pt", state())
            if step % int(t["keep_every"]) == 0 or step == max_steps:
                save_checkpoint(ckpt_dir / f"step_{step:07d}.pt", state())
    except KeyboardInterrupt:
        print(f"Interrupted at step {step}; saving checkpoint")
        save_checkpoint(ckpt_dir / "last.pt", state())
        raise
    out = {"step": step, "run_dir": run_dir.as_posix(), "ckpt_dir": ckpt_dir.as_posix()}
    if device.type == "cuda":
        out["max_mem_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
        out["max_mem_reserved_mb"] = torch.cuda.max_memory_reserved() / 2**20
    return out


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    """Load a spectrogram-GAN config; SPRSound configs get their task-dependent data fields
    (classes, level, manifest, splits dir) filled from ``data.task`` (src.specgan.sprsound)."""
    from .sprsound import resolve_config
    return resolve_config(load_gan_config(path or project_path(DEFAULT_CONFIG), overrides))


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the conditional spectrogram GAN")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    print(train(load_config(a.config, a.set), a.run_name, a.resume))


if __name__ == "__main__":
    main()
