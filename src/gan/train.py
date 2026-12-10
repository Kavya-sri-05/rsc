"""Configurable, resumable conditional WaveGAN (WGAN-GP) training on ICBHI *training* cycles.

    python -m src.gan.train --config configs/gan_icbhi.yaml --run-name icbhi_strict_v1
    python -m src.gan.train --run-name icbhi_strict_v1 --resume auto          # continue
    python -m src.gan.train --run-name smoke --set train.max_steps=20 train.batch_size=2

One "step" = n_critic critic updates + 1 generator update.
Outputs (all git-ignored):  checkpoints/<run>/last.pt, step_XXXXXXX.pt
                            runs/<run>/config.yaml, train_log.csv, samples/step_XXXXXXX.png|.wav
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import yaml

from .utils import (config_hash, keep_system_awake, load_gan_config, project_path,
                    seed_everything)


def configure_cache_dirs(cfg: dict) -> None:
    """Keep matplotlib / CUDA kernel caches inside the project (E:) instead of C:."""
    cache = project_path(cfg.get("runtime", {}).get("cache_dir", "runs/.cache"))
    for var, sub in (("MPLCONFIGDIR", "matplotlib"), ("CUDA_CACHE_PATH", "cuda"),
                     ("TORCH_HOME", "torch")):
        if var not in os.environ:
            (cache / sub).mkdir(parents=True, exist_ok=True)
            os.environ[var] = str(cache / sub)


# torch is imported lazily (after cache env vars are set) inside the functions below.
def _ema_update(ema, model, decay: float) -> None:
    import torch
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


def ema_decay_at(step: int, decay: float, warmup: bool) -> float:
    """EMA decay for the update that follows generator step ``step`` (0-based)."""
    return min(decay, (1.0 + step) / (10.0 + step)) if warmup else decay


def _rng_state() -> dict:
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s: dict) -> None:
    import torch
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(path: Path, state: dict) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)                       # atomic: never leaves a half-written last.pt


def _data_fingerprint(summary: dict) -> dict:
    return {k: summary[k] for k in ("protocol", "processed_root", "source_manifest_sha256",
                                    "split_seed", "val_fraction_target")} | \
           {"n_gan_train": summary["n_rows"]["gan_train"]}


def _save_samples(g_ema, fixed_z, fixed_y, classes, sr, out_dir: Path, step: int,
                  save_audio: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa
    import torch

    g_ema.eval()
    with torch.no_grad():
        x = g_ema(fixed_z, fixed_y).squeeze(1).float().cpu().numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(x)
    fig, axes = plt.subplots(n, 1, figsize=(8, 1.6 * n), squeeze=False)
    for i in range(n):
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=x[i], sr=sr, n_fft=1024,
                                                               hop_length=256, n_mels=64))
        axes[i, 0].imshow(m, origin="lower", aspect="auto", cmap="magma")
        axes[i, 0].set_ylabel(classes[int(fixed_y[i])], fontsize=7)
        axes[i, 0].set_xticks([]); axes[i, 0].set_yticks([])
    fig.suptitle(f"G_ema samples, step {step}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / f"step_{step:07d}.png", dpi=80)
    plt.close(fig)
    if save_audio:
        import soundfile as sf
        for i in range(n):
            sf.write(out_dir / f"step_{step:07d}_{i:02d}_{classes[int(fixed_y[i])]}.wav", x[i], sr)


def train(cfg: dict, run_name: str, resume: str | None = None) -> dict:
    configure_cache_dirs(cfg)
    if cfg.get("runtime", {}).get("prevent_sleep", True):
        keep_system_awake(True)
    import torch

    from .dataset import assert_training_only, make_loader
    from .losses import (GradBalancer, critic_loss, critic_terms, generator_loss,
                         generator_loss_aux, generator_terms)
    from .models import build_models, count_params
    from .splits import load_split, official_partition_patients
    from ..config import load_config as load_preprocess_config

    d, t = cfg["data"], cfg["train"]
    classes, sample_len, sr = list(d["classes"]), int(d["sample_len"]), int(d["sr"])
    device = torch.device("cuda" if torch.cuda.is_available() and t.get("device", "auto") != "cpu"
                          else "cpu")
    torch.backends.cudnn.benchmark = bool(t.get("cudnn_benchmark", True))

    run_dir = project_path(t["out_dir"]) / run_name
    ckpt_dir = project_path(t["ckpt_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- data (training only)
    gan_train, val, summary = load_split(cfg)
    test_patients = None
    if summary["protocol"] == "strict":
        pcfg = load_preprocess_config(project_path(d["preprocess_config"]))
        test_patients = official_partition_patients(
            project_path(pcfg["paths"]["icbhi_dir"]), pcfg["icbhi"]["split_file_name"])["test"]
    assert_training_only(gan_train, set(val["patient_id"].astype(str)), test_patients)
    fingerprint = _data_fingerprint(summary)

    seed_everything(int(cfg["seed"]))
    loader, sampler = make_loader(gan_train, project_path(d["processed_root"]), classes,
                                  sample_len, int(t["batch_size"]), bool(t["balanced_sampling"]),
                                  int(cfg["seed"]), int(t.get("num_workers", 0)))
    it = iter(loader)                         # before any RNG restore (see make_loader)

    # ---------------------------------------------------------------- models / optimisers
    g, c = build_models(cfg)
    g, c = g.to(device), c.to(device)
    g_ema = copy.deepcopy(g).eval().requires_grad_(False)
    betas = tuple(t["betas"])
    opt_g = torch.optim.Adam(g.parameters(), lr=float(t["lr_g"]), betas=betas)
    opt_c = torch.optim.Adam(c.parameters(), lr=float(t["lr_d"]), betas=betas)
    # gradient-balanced auxiliary weights (only with model.aux_head and train.aux_balance)
    aux_balance = str(t.get("aux_balance", "none"))
    if aux_balance not in ("none", "grad_norm"):
        raise ValueError(f"train.aux_balance must be none|grad_norm, got {aux_balance}")
    if aux_balance == "grad_norm" and not c.has_aux:
        raise ValueError("train.aux_balance=grad_norm requires model.aux_head=true")
    bal_kw = dict(target_ratio=float(t.get("aux_target_ratio", 0.5)),
                  w_min=float(t.get("aux_weight_min", 1.0)), w_max=float(t.get("aux_weight_max", 1e4)),
                  beta=float(t.get("aux_balance_ema", 0.9)))
    bal_d = GradBalancer(**bal_kw) if aux_balance == "grad_norm" else None
    bal_g = GradBalancer(**bal_kw) if aux_balance == "grad_norm" else None

    n_fixed = int(t.get("samples_per_class", 2))
    gen = torch.Generator(device="cpu").manual_seed(int(cfg["seed"]) + 1)
    fixed_y = torch.arange(len(classes)).repeat_interleave(n_fixed)
    fixed_z = torch.randn(len(fixed_y), g.latent_dim, generator=gen)

    step = 0
    if resume:
        ckpt_path = ckpt_dir / "last.pt" if resume == "auto" else Path(resume)
        if ckpt_path.exists():
            # map to CPU: RNG states must stay CPU ByteTensors; load_state_dict moves weights
            # and optimiser state onto the parameters' device.
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if ck["data_fingerprint"] != fingerprint:
                raise RuntimeError("Checkpoint was trained on a different data split; refusing "
                                   f"to resume.\nckpt: {ck['data_fingerprint']}\nnow : {fingerprint}")
            if ck["model_config"] != cfg["model"]:
                raise RuntimeError("Model config differs from the checkpoint; refusing to resume")
            g.load_state_dict(ck["generator"]); c.load_state_dict(ck["critic"])
            g_ema.load_state_dict(ck["generator_ema"])
            opt_g.load_state_dict(ck["opt_g"]); opt_c.load_state_dict(ck["opt_c"])
            sampler.load_state_dict(ck["sampler"]); _set_rng_state(ck["rng"])
            if bal_d is not None:
                bal_d.load_state_dict(ck["balancers"]["critic"])
                bal_g.load_state_dict(ck["balancers"]["generator"])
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
    fields = ["step", "d_loss", "g_loss", "w_dist", "gp", "d_real", "d_fake",
              "d_input_grad_norm", "d_param_grad_norm", "g_param_grad_norm",
              "fake_rms", "fake_abs_max", "fake_sat_frac", "real_rms",
              "sec_per_step", "max_mem_alloc_mb", "max_mem_reserved_mb"]
    aux_weight = float(t.get("aux_weight", 1.0)) if c.has_aux else 0.0
    if c.has_aux and aux_weight <= 0:
        raise ValueError("model.aux_head is enabled but train.aux_weight <= 0")
    if aux_weight > 0:
        fields = fields[:-3] + ["aux_real_ce", "aux_real_acc", "g_adv", "aux_fake_ce",
                                "aux_fake_acc"] + fields[-3:]
    if bal_d is not None:
        fields = fields[:-3] + ["lambda_d", "lambda_g", "d_ref_grad_adv", "d_ref_grad_cls",
                                "g_ref_grad_adv", "g_ref_grad_cls"] + fields[-3:]
    if log_path.exists():                     # drop rows beyond the resumed step
        with open(log_path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) <= step]
    else:
        rows = []
    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    print(f"device={device} | G params={count_params(g):,} | D params={count_params(c):,} | "
          f"gan_train={len(gan_train)} cycles | protocol={summary['protocol']} | "
          f"batch={t['batch_size']} n_critic={t['n_critic']}")

    def state() -> dict:
        return {"step": step, "generator": g.state_dict(), "critic": c.state_dict(),
                "generator_ema": g_ema.state_dict(), "opt_g": opt_g.state_dict(),
                "opt_c": opt_c.state_dict(), "sampler": sampler.state_dict(),
                "rng": _rng_state(), "fixed_z": fixed_z.cpu(), "fixed_y": fixed_y.cpu(),
                "model_config": cfg["model"], "config": cfg, "config_hash": config_hash(cfg),
                "data_fingerprint": fingerprint, "classes": classes, "sr": sr,
                "balancers": None if bal_d is None else {"critic": bal_d.state_dict(),
                                                         "generator": bal_g.state_dict()},
                "sample_len": sample_len, "torch_version": torch.__version__}

    max_steps, n_critic = int(t["max_steps"]), int(t["n_critic"])
    gp_lambda, ema_decay = float(t["gp_lambda"]), float(t["ema_decay"])
    ema_warmup = bool(t.get("ema_warmup", False))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0, last_log = time.time(), step
    stats: dict = {}
    acc: dict[str, list[float]] = {}          # metrics averaged over each logging window

    def _grad_norm(module) -> float:
        sq = [p.grad.detach().pow(2).sum() for p in module.parameters() if p.grad is not None]
        return float(torch.stack(sq).sum().sqrt()) if sq else 0.0

    try:
        while step < max_steps:
            g.train(); c.train()
            for _ in range(n_critic):
                real, y = next(it)
                real, y = real.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.no_grad():
                    fake = g(g.sample_latent(real.size(0), device), y)
                if bal_d is not None:      # class weight from measured gradient norms
                    adv_c, ce_c, stats = critic_terms(c, real, fake, y, gp_lambda)
                    lam_d, bst = bal_d.update(adv_c, ce_c, c.reference_param())
                    loss_c = adv_c + lam_d * ce_c
                    stats |= {"d_loss": loss_c.item(), "lambda_d": lam_d,
                              "d_ref_grad_adv": bst["ref_grad_adv"], "d_ref_grad_cls": bst["ref_grad_cls"]}
                else:
                    loss_c, stats = critic_loss(c, real, fake, y, gp_lambda, aux_weight)
                opt_c.zero_grad(set_to_none=True)
                loss_c.backward()
                stats["d_param_grad_norm"] = _grad_norm(c)
                opt_c.step()
                for k, v in stats.items():
                    acc.setdefault(k, []).append(v)

            c.requires_grad_(False)
            fake = g(g.sample_latent(y.size(0), device), y)
            if bal_g is not None:       # balanced adversarial + class gradient via fakes
                adv_g, ce_g, aux_g = generator_terms(c, fake, y)
                lam_g, bst = bal_g.update(adv_g, ce_g, g.reference_param())
                loss_g = adv_g + lam_g * ce_g
                aux_g |= {"lambda_g": lam_g, "g_ref_grad_adv": bst["ref_grad_adv"],
                          "g_ref_grad_cls": bst["ref_grad_cls"]}
            elif aux_weight > 0:        # adversarial + class-prediction gradient via fakes
                loss_g, aux_g = generator_loss_aux(c, fake, y, aux_weight)
            else:
                loss_g, aux_g = generator_loss(c, fake, y), {}
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            g_stats = {"g_loss": loss_g.item(), "g_param_grad_norm": _grad_norm(g), **aux_g}
            opt_g.step()
            c.requires_grad_(True)
            # EMA warm-up: decay_t = min(decay, (1+t)/(10+t)) so early averages are not
            # dominated by the random initial weights (0.999**500 = 0.61 without warm-up).
            _ema_update(g_ema, g, ema_decay_at(step, ema_decay, ema_warmup))
            step += 1
            with torch.no_grad():
                f = fake.detach()
                g_stats |= {"fake_rms": f.pow(2).mean().sqrt().item(),
                            "fake_abs_max": f.abs().amax(dim=(1, 2)).mean().item(),
                            "fake_sat_frac": (f.abs() > 0.99).float().mean().item(),
                            "real_rms": real.pow(2).mean().sqrt().item()}
            for k, v in g_stats.items():
                acc.setdefault(k, []).append(v)

            if not all(np.isfinite(v) for v in (stats | g_stats).values()):
                raise FloatingPointError(f"Non-finite value at step {step}: {stats | g_stats}")

            if step % int(t["log_every"]) == 0 or step == max_steps:
                dt = (time.time() - t0) / max(step - last_log, 1)
                t0, last_log = time.time(), step
                mem = (torch.cuda.max_memory_allocated() / 2**20,
                       torch.cuda.max_memory_reserved() / 2**20) if device.type == "cuda" else (0, 0)
                row = {"step": step, **{k: round(float(np.mean(v)), 5) for k, v in acc.items()},
                       "sec_per_step": round(dt, 4),
                       "max_mem_alloc_mb": round(mem[0], 1), "max_mem_reserved_mb": round(mem[1], 1)}
                acc = {}
                with open(log_path, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=fields).writerow(row)
                print(" | ".join(f"{k}={v}" for k, v in row.items()))
            if step % int(t["sample_every"]) == 0 or step == max_steps:
                _save_samples(g_ema, fixed_z, fixed_y, classes, sr, run_dir / "samples", step,
                              bool(t.get("save_audio", True)))
            if step % int(t["ckpt_every"]) == 0 or step == max_steps:
                save_checkpoint(ckpt_dir / "last.pt", state())
            if step % int(t["keep_every"]) == 0 or step == max_steps:   # independent of ckpt_every
                save_checkpoint(ckpt_dir / f"step_{step:07d}.pt", state())
    except KeyboardInterrupt:
        print(f"Interrupted at step {step}; saving checkpoint")
        save_checkpoint(ckpt_dir / "last.pt", state())
        raise
    result = {"step": step, "run_dir": run_dir.as_posix(), "ckpt_dir": ckpt_dir.as_posix(),
              "last_stats": stats}
    if device.type == "cuda":
        result["max_mem_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
        result["max_mem_reserved_mb"] = torch.cuda.max_memory_reserved() / 2**20
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the conditional WaveGAN (WGAN-GP)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--resume", default=None, help="'auto' (checkpoints/<run>/last.pt) or a path")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.batch_size=4")
    args = ap.parse_args()
    cfg = load_gan_config(args.config, args.set)
    print(train(cfg, args.run_name, args.resume))


if __name__ == "__main__":
    main()
