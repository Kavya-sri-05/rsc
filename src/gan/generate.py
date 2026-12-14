"""Generate synthetic training waveforms + a provenance manifest from a GAN checkpoint.

    python -m src.gan.generate --checkpoint checkpoints/<run>/last.pt \
        --counts Crackle=100 Wheeze=100 Both=100 [--seed 1234] [--use-raw-generator]

Output (git-ignored):  <synthetic_root>/icbhi/cycle/<run>_s<step>_seed<seed>/
                          train/<sample_id>.npy     float32 (sample_len,), peak-normalised
                          manifest_train_synthetic.csv
Peak normalisation reuses Module 1's ``normalize_amplitude`` so synthetic samples match the
real preprocessing exactly. The EMA generator is used by default.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..audio_utils import normalize_amplitude
from .synthetic import make_rows, synthetic_sample_id, validate_synthetic_manifest
from .train import configure_cache_dirs
from .utils import file_sha256, load_gan_config, project_path


def generate(checkpoint: str | Path, counts: dict[str, int], seed: int, out_root: str | Path,
             batch_size: int = 8, use_ema: bool = True, device: str | None = None) -> Path:
    import torch

    from .models import build_models

    checkpoint = Path(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg, classes = ck["config"], ck["classes"]
    run = Path(checkpoint).parent.name
    step, sr, length = int(ck["step"]), int(ck["sr"]), int(ck["sample_len"])
    norm_method = cfg["data"].get("normalize", "peak")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    g, _ = build_models(cfg)
    g.load_state_dict(ck["generator_ema" if use_ema else "generator"])
    g = g.to(dev).eval()

    out_dir = Path(out_root) / "icbhi" / "cycle" / f"{run}_s{step}_seed{seed}"
    if (out_dir / "manifest_train_synthetic.csv").exists():
        raise FileExistsError(f"{out_dir} already exists; choose another seed")
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    ckpt_sha, rows = file_sha256(checkpoint), []
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for name, n in counts.items():
        if name not in classes:
            raise ValueError(f"Unknown class {name}; expected one of {classes}")
        label_id, done = classes.index(name), 0
        while done < n:
            b = min(batch_size, n - done)
            z = torch.randn(b, g.latent_dim, generator=gen).to(dev)
            y = torch.full((b,), label_id, dtype=torch.long, device=dev)
            with torch.no_grad():
                x = g(z, y).squeeze(1).float().cpu().numpy()
            idx, paths, silent = list(range(done, done + b)), [], []
            for i, xi in zip(idx, x):
                xi, s = normalize_amplitude(xi.astype(np.float32), norm_method)
                sid = synthetic_sample_id(run, step, name, seed, i)
                rel = f"train/{sid}.npy"
                np.save(out_dir / rel, xi.astype(np.float32))
                paths.append(rel); silent.append(s)
            rows += make_rows(run=run, step=step, label_name=name, label_id=label_id, seed=seed,
                              indices=idx, npy_paths=paths, silent=silent, ckpt_sha=ckpt_sha,
                              config_hash=ck["config_hash"],
                              protocol=ck["data_fingerprint"]["protocol"],
                              data_fp=ck["data_fingerprint"], duration_sec=length / sr)
            done += b
    df = pd.DataFrame(rows)
    validate_synthetic_manifest(df)
    df.to_csv(out_dir / "manifest_train_synthetic.csv", index=False)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic minority-class waveforms")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--counts", nargs="+", required=True, help="Class=N pairs")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--use-raw-generator", action="store_true")
    ap.add_argument("--config", default=None, help="only used for synthetic_root / cache dirs")
    args = ap.parse_args()
    cfg = load_gan_config(args.config)
    configure_cache_dirs(cfg)
    counts = {k: int(v) for k, v in (c.split("=") for c in args.counts)}
    out = generate(args.checkpoint, counts, args.seed, project_path(cfg["data"]["synthetic_root"]),
                   args.batch_size, not args.use_raw_generator)
    print("written:", out.as_posix())


if __name__ == "__main__":
    main()
