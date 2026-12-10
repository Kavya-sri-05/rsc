"""Generate synthetic ICBHI cycles from a spectrogram-GAN checkpoint, with provenance.

    python -m src.specgan.generate --checkpoint checkpoints/specgan/<run>/step_0001000.pt \
        --counts Crackle=8 Wheeze=8 Both=8 --seed 7 [--out-root data/synthetic_specgan_preview]

Output layout and manifest schema are identical to the waveform GAN (src.gan.synthetic):
<out_root>/icbhi/cycle/<run>_s<step>_seed<seed>/train/<sample_id>.npy and
manifest_train_synthetic.csv. Every row has synthetic=True, a null patient_id, split=train,
a unique sample_id and generator provenance (run, step, checkpoint sha256, config hash, data
split fingerprint, seed, latent index). Waveforms are Griffin-Lim reconstructions,
peak-normalised with Member 1's normalize_amplitude: mono float32, 16 kHz, 128000 samples.
Optional and training-only: nothing here touches real, validation or test data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..audio_utils import normalize_amplitude
from ..gan.synthetic import make_rows, synthetic_sample_id, validate_synthetic_manifest
from ..gan.train import configure_cache_dirs
from ..gan.utils import file_sha256, project_path


def generate(checkpoint: str | Path, counts: dict[str, int], seed: int, out_root: str | Path,
             batch_size: int = 8, use_ema: bool = True, device: str | None = None,
             quality_status: str = "unvalidated") -> Path:
    """``quality_status`` is written to every row: "unvalidated" unless the checkpoint passed
    all pre-registered criteria (docs/module1_part2_specgan.md); downstream use should filter
    on it."""
    import torch
    from .models import build_models, spec_config
    from .spectral import gan_to_waveform

    checkpoint = Path(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ck.get("kind") != "specgan":
        raise ValueError("not a spectrogram-GAN checkpoint")
    cfg, classes = ck["config"], ck["classes"]
    configure_cache_dirs(cfg)
    run, step = checkpoint.parent.name, int(ck["step"])
    sr, length = int(ck["sr"]), int(ck["sample_len"])
    sc, gl_iters = spec_config(cfg), int(cfg["spec"]["gl_iters"])
    dataset, level = cfg["data"].get("dataset", "icbhi"), cfg["data"].get("level", "cycle")
    label_columns = cfg["data"].get("synthetic_label_columns")      # required for non-ICBHI
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    g, _ = build_models(cfg)
    g.load_state_dict(ck["generator_ema" if use_ema else "generator"]); g = g.to(dev).eval()

    out_dir = Path(out_root) / cfg["data"].get("dataset", "icbhi") / cfg["data"].get("level", "cycle")         / f"{run}_s{step}_seed{seed}"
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
            with torch.no_grad():
                t = g(z, torch.full((b,), label_id, dtype=torch.long, device=dev)).float()
                x = gan_to_waveform(t, sc, gl_iters, seed=seed).cpu().numpy()
            idx, paths, silent = list(range(done, done + b)), [], []
            for i, xi in zip(idx, x):
                xi, s = normalize_amplitude(xi.astype(np.float32), cfg["data"].get("normalize", "peak"))
                if xi.shape != (length,) or not np.isfinite(xi).all():
                    raise RuntimeError("generated waveform violates the Member 1 format")
                rel = f"train/{synthetic_sample_id(run, step, name, seed, i, dataset)}.npy"
                np.save(out_dir / rel, xi.astype(np.float32))
                paths.append(rel); silent.append(s)
            rows += make_rows(run=run, step=step, label_name=name, label_id=label_id, seed=seed,
                              indices=idx, npy_paths=paths, silent=silent, ckpt_sha=ckpt_sha,
                              config_hash=ck["config_hash"], protocol=ck["data_fingerprint"]["protocol"],
                              data_fp=ck["data_fingerprint"], duration_sec=length / sr,
                              dataset=dataset, level=level,
                              label_columns=None if label_columns is None else label_columns[name])
            done += b
    df = pd.DataFrame(rows)
    df["generator_kind"] = "specgan_griffinlim"
    df["quality_status"] = quality_status
    validate_synthetic_manifest(df)
    df.to_csv(out_dir / "manifest_train_synthetic.csv", index=False)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic cycles (spectrogram GAN)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--counts", nargs="+", required=True, help="e.g. Crackle=8 Wheeze=8")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-root", default="data/synthetic_specgan_preview")
    ap.add_argument("--raw", action="store_true", help="use the raw (non-EMA) generator")
    ap.add_argument("--quality-status", default="unvalidated", choices=["unvalidated", "validated"])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    counts = {k: int(v) for k, v in (c.split("=") for c in a.counts)}
    print(generate(a.checkpoint, counts, a.seed, project_path(a.out_root), use_ema=not a.raw,
                   device=a.device, quality_status=a.quality_status))


if __name__ == "__main__":
    main()
