"""Measure peak GPU memory and speed of one full WGAN-GP training step per batch size.

Uses random tensors only (no dataset access), so it is safe to run anywhere.

    python -m src.gan.memprobe --batch-sizes 2 4 8 [--set model.g_channels=[512,256,128,64,32]]
"""
from __future__ import annotations

import argparse
import time

from .train import configure_cache_dirs
from .utils import load_gan_config


def probe(cfg: dict, batch_size: int, repeats: int = 3) -> dict:
    import torch

    from .losses import critic_loss, generator_loss
    from .models import build_models, count_params

    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    g, c = build_models(cfg)
    g, c = g.to(dev), c.to(dev)
    t = cfg["train"]
    opt_g = torch.optim.Adam(g.parameters(), lr=1e-4, betas=tuple(t["betas"]))
    opt_c = torch.optim.Adam(c.parameters(), lr=1e-4, betas=tuple(t["betas"]))
    n_classes, length = len(cfg["data"]["classes"]), int(cfg["data"]["sample_len"])
    times = []
    try:
        for r in range(repeats + 1):                         # first iteration = warm-up
            torch.cuda.synchronize(); t0 = time.time()
            real = torch.rand(batch_size, 1, length, device=dev) * 2 - 1
            y = torch.randint(0, n_classes, (batch_size,), device=dev)
            with torch.no_grad():
                fake = g(g.sample_latent(batch_size, dev), y)
            loss_c, _ = critic_loss(c, real, fake, y, float(t["gp_lambda"]))
            opt_c.zero_grad(set_to_none=True); loss_c.backward(); opt_c.step()
            c.requires_grad_(False)
            loss_g = generator_loss(c, g(g.sample_latent(batch_size, dev), y), y)
            opt_g.zero_grad(set_to_none=True); loss_g.backward(); opt_g.step()
            c.requires_grad_(True)
            torch.cuda.synchronize()
            if r:
                times.append(time.time() - t0)
        free, total = torch.cuda.mem_get_info()
        out = {"batch_size": batch_size, "ok": True,
               "max_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
               "max_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
               "device_total_mb": round(total / 2**20, 1),
               "sec_per_critic_plus_gen_iter": round(sum(times) / len(times), 4),
               "est_sec_per_step": round(sum(times) / len(times) * int(t["n_critic"]), 3),
               "g_params": count_params(g), "d_params": count_params(c)}
    except torch.cuda.OutOfMemoryError:
        out = {"batch_size": batch_size, "ok": False, "error": "CUDA out of memory"}
    del g, c, opt_g, opt_c
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_gan_config(args.config, args.set)
    configure_cache_dirs(cfg)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    torch.backends.cudnn.benchmark = True
    print(f"GPU: {torch.cuda.get_device_name(0)} | g_channels={cfg['model']['g_channels']} "
          f"d_channels={cfg['model']['d_channels']}")
    for b in args.batch_sizes:
        print(probe(cfg, b))


if __name__ == "__main__":
    main()
