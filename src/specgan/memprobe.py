"""Measure peak GPU memory of one full spectrogram-GAN training step per batch size.

    python -m src.specgan.memprobe --batch 8 16

Uses random waveforms (no patient data). Writes runs/specgan/memprobe.json.
"""
from __future__ import annotations

import argparse
import json

from ..gan.train import configure_cache_dirs
from ..gan.utils import project_path, write_json
from .train import autocast_ctx, d_hinge, g_hinge, load_config


def probe(cfg: dict, batch: int, n_critic: int = 2, repeats: int = 3, amp: str = "bf16",
          benchmark: bool = False) -> dict:
    import time
    import torch
    from .models import build_models, spec_config
    from .spectral import waveform_to_gan
    dev = torch.device("cuda")
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.backends.cudnn.benchmark = benchmark
    ac = autocast_ctx(amp)
    sc = spec_config(cfg)
    g, D = (m.to(dev) for m in build_models(cfg))
    og = torch.optim.Adam(g.parameters(), 1e-4, betas=(0.0, 0.999))
    od = torch.optim.Adam(D.parameters(), 4e-4, betas=(0.0, 0.999))
    y = torch.randint(0, 4, (batch,), device=dev)
    times = []
    try:
        for r in range(repeats):
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(n_critic):
                w = torch.rand(batch, sc.length, device=dev) * 2 - 1
                with torch.no_grad():
                    real = waveform_to_gan(w, sc)
                    with ac():
                        fake = g(g.sample_latent(batch, dev), y)
                with ac():
                    loss = d_hinge(D(real, y).float(), D(fake, y).float())
                od.zero_grad(); loss.backward(); od.step()
            D.requires_grad_(False)
            with ac():
                loss = g_hinge(D(g(g.sample_latent(batch, dev), y), y).float())
            og.zero_grad(); loss.backward(); og.step()
            D.requires_grad_(True)
            torch.cuda.synchronize(); times.append(time.time() - t0)
        res = {"batch": batch, "amp": amp, "cudnn_benchmark": benchmark, "ok": True, "sec_per_step": round(min(times[1:] or times), 3)}
    except torch.cuda.OutOfMemoryError:
        res = {"batch": batch, "amp": amp, "cudnn_benchmark": benchmark, "ok": False, "error": "CUDA out of memory"}
    res |= {"peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "device_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1)}
    del g, D, og, od
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--amp", default="bf16", choices=["none", "bf16"])
    a = ap.parse_args()
    cfg = load_config()
    configure_cache_dirs(cfg)
    res = [probe(cfg, b, amp=a.amp) for b in a.batch]
    for r in res:
        print(json.dumps(r))
    out = project_path(f"runs/specgan/memprobe_{a.amp}_b{'-'.join(map(str, a.batch))}.json")
    write_json(out, {"results": res})


if __name__ == "__main__":
    main()
