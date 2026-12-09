"""Class-specific diagnostics for a GAN checkpoint (evaluation only; aggregate output only).

    python -m src.gan.class_analysis --run-name <run> --checkpoint <ckpt> [--generators raw ema]

Questions addressed
-------------------
1. Class-specific spectra: is synthetic class i spectrally closest to real class i?
   Distance = RMS difference (dB) between 64-band mean log-mel spectra. The same matrix for
   REAL validation vs REAL GAN-train shows how separable the real classes are by this measure.
2. Per-class descriptors (RMS, spectral centroid, envelope periodicity, tonal lines) for
   synthetic vs real classes.
3. Device-shortcut probe: ICBHI classes are strongly confounded with recording device. A
   logistic device classifier is trained on real GAN-train cycles (devices with >= 30 cycles),
   checked on real validation, then applied to each synthetic class. If synthetic classes differ
   mainly in predicted device in the same way the real class/device mix differs, class
   "conditioning" may be a device shortcut rather than genuine adventitious-sound features.

Real data: GAN-train and validation only. Output: runs/gan/<run>/class_analysis_s<step>_<gen>/
(never overwritten): class_analysis.json, class_mean_spectra.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..audio_utils import normalize_amplitude
from .evaluate import _plt, logmel, temporal_descriptors, tonal_excess_db
from .train import configure_cache_dirs
from .utils import load_gan_config, project_path, write_json

MIN_DEVICE_CYCLES = 30


def _clip_features(x: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, dict]:
    import librosa
    m = logmel(x, sr)
    s = np.abs(librosa.stft(x, n_fft=1024, hop_length=512))
    desc = {"rms": float(np.sqrt(np.mean(x ** 2))),
            "centroid_hz": float(np.median(librosa.feature.spectral_centroid(S=s, sr=sr))),
            "tonal_excess_db": tonal_excess_db(x), **temporal_descriptors(x, sr)}
    return m.mean(1), np.concatenate([m.mean(1), m.std(1)]), desc


def _dist_matrix(a: dict, b: dict, classes) -> list[list[float]]:
    return [[round(float(np.sqrt(np.mean((a[i] - b[j]) ** 2))), 3) for j in classes] for i in classes]


def analyse(cfg: dict, run_name: str, checkpoint: Path, use_ema: bool, n: int, seed: int) -> dict:
    configure_cache_dirs(cfg)
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .models import build_models
    from .splits import load_split

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    mcfg, classes, sr, step = ck["config"], ck["classes"], int(ck["sr"]), int(ck["step"])
    tag = "ema" if use_ema else "raw"
    out = project_path(cfg["train"]["out_dir"]) / run_name / f"class_analysis_s{step:07d}_{tag}"
    if (out / "class_analysis.json").exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    tr, va, summary = load_split(cfg)
    if summary["source_manifest_sha256"] != ck["data_fingerprint"]["source_manifest_sha256"]:
        raise RuntimeError("Split differs from the checkpoint's training split")
    root = project_path(cfg["data"]["processed_root"])
    rng = np.random.default_rng(seed)

    def load(df):
        return [np.load(root / p).astype(np.float32) for p in df["npy_path"]]

    def sample(df, k):
        return df.iloc[rng.choice(len(df), min(k, len(df)), replace=False)]

    # ---- real per-class samples (GAN-train and validation) + their features
    real = {}
    for split, df in (("train", tr), ("val", va)):
        for c in classes:
            sub = sample(df[df["label_name"].eq(c)], n)
            feats = [_clip_features(x, sr) for x in load(sub)]
            real[(split, c)] = feats

    # ---- device probe trained on real GAN-train only (balanced subsample per device)
    devs = [d for d, k in tr["device"].value_counts().items() if k >= MIN_DEVICE_CYCLES]
    dev_tr = pd.concat([sample(tr[tr["device"].eq(d)], 150) for d in devs])
    dev_va = va[va["device"].isin(devs)]
    dev_va = pd.concat([sample(dev_va[dev_va["device"].eq(d)], 100) for d in devs
                        if dev_va["device"].eq(d).any()])
    Xd_tr = np.stack([_clip_features(x, sr)[1] for x in load(dev_tr)])
    Xd_va = np.stack([_clip_features(x, sr)[1] for x in load(dev_va)])
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    probe.fit(Xd_tr, dev_tr["device"].to_numpy())
    dev_val_bacc = balanced_accuracy_score(dev_va["device"].to_numpy(), probe.predict(Xd_va))

    # ---- synthetic per-class samples
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g, _ = build_models(mcfg)
    g.load_state_dict(ck["generator_ema" if use_ema else "generator"]); g = g.to(dev).eval()
    gen = torch.Generator().manual_seed(seed)
    syn = {}
    with torch.no_grad():
        for i, c in enumerate(classes):
            xs = []
            for b0 in range(0, n, 8):
                b = min(8, n - b0)
                z = torch.randn(b, g.latent_dim, generator=gen).to(dev)
                xs += [normalize_amplitude(x)[0] for x in
                       g(z, torch.full((b,), i, device=dev)).squeeze(1).float().cpu().numpy()]
            syn[c] = [_clip_features(x, sr) for x in xs]
    del g

    mean_spec = lambda feats: np.mean([f[0] for f in feats], axis=0)  # noqa: E731
    ms_syn = {c: mean_spec(syn[c]) for c in classes}
    ms_tr = {c: mean_spec(real[("train", c)]) for c in classes}
    ms_va = {c: mean_spec(real[("val", c)]) for c in classes}
    d_syn = _dist_matrix(ms_syn, ms_tr, classes)
    d_val = _dist_matrix(ms_va, ms_tr, classes)
    diag_min = lambda d: int(sum(int(np.argmin(r)) == i for i, r in enumerate(d)))  # noqa: E731
    syn_between = [d_syn[i][j] for i in range(4) for j in range(4) if i != j]

    def desc_median(feats):
        df = pd.DataFrame([f[2] for f in feats])
        return {k: round(float(v), 4) for k, v in df.median().items()}

    dev_pred = {c: pd.Series(probe.predict(np.stack([f[1] for f in syn[c]]))).value_counts(normalize=True)
                .reindex(devs, fill_value=0).round(3).to_dict() for c in classes}
    dev_real_mix = {c: tr.loc[tr["label_name"].eq(c), "device"].value_counts(normalize=True)
                    .reindex(devs, fill_value=0).round(3).to_dict() for c in classes}
    syn_spread = float(np.mean([np.abs(np.array(list(dev_pred[a].values())) -
                                       np.array(list(dev_pred[b].values()))).sum()
                                for a in classes for b in classes if a < b]))
    real_spread = float(np.mean([np.abs(np.array(list(dev_real_mix[a].values())) -
                                        np.array(list(dev_real_mix[b].values()))).sum()
                                 for a in classes for b in classes if a < b]))

    res = {
        "checkpoint": Path(checkpoint).as_posix(), "step": step, "generator": tag,
        "n_per_class": n, "seed": seed, "classes": classes,
        "spectral_distance_dB(rows=synthetic class, cols=real GAN-train class)": d_syn,
        "spectral_distance_dB(rows=real val class, cols=real GAN-train class)": d_val,
        "diagonal_is_row_min": {"synthetic": diag_min(d_syn), "real_val": diag_min(d_val),
                                "of": len(classes)},
        "synthetic_between_class_spectral_spread_dB": round(float(np.mean(syn_between)), 3),
        "real_between_class_spectral_spread_dB": round(float(np.mean(
            [np.sqrt(np.mean((ms_tr[a] - ms_tr[b]) ** 2)) for a in classes for b in classes if a != b])), 3),
        "descriptors_median": {c: {"synthetic": desc_median(syn[c]),
                                   "real_train": desc_median(real[("train", c)])} for c in classes},
        "device_probe": {
            "devices": devs, "real_val_balanced_accuracy": round(float(dev_val_bacc), 4),
            "synthetic_predicted_device_by_class": dev_pred,
            "real_train_device_mix_by_class": dev_real_mix,
            "mean_pairwise_L1_between_classes": {"synthetic_predicted": round(syn_spread, 3),
                                                 "real_mix": round(real_spread, 3)},
        },
    }
    write_json(out / "class_analysis.json", res)

    plt = _plt()
    fig, axes = plt.subplots(1, len(classes), figsize=(3.3 * len(classes), 2.8), sharey=True)
    for ax, c in zip(axes, classes):
        for k, cc in enumerate(classes):
            ax.plot(ms_tr[cc], color=f"C{k}", lw=0.8, alpha=0.35)
        ax.plot(ms_tr[c], color="k", lw=1.4, label=f"real {c}")
        ax.plot(ms_syn[c], color="tab:red", lw=1.4, ls="--", label=f"synthetic {c}")
        ax.set_title(c, fontsize=9); ax.set_xlabel("mel band", fontsize=8); ax.grid(alpha=0.3)
        ax.legend(fontsize=6)
    axes[0].set_ylabel("mean log-mel (dB)")
    fig.suptitle(f"Class mean spectra: synthetic ({tag}, step {step}) vs real GAN-train "
                 "(faint: all real classes)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "class_mean_spectra.png", dpi=85); plt.close(fig)
    res["output_dir"] = out.as_posix()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Class-specific GAN diagnostics (aggregate only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--generators", nargs="+", default=["raw"], choices=["raw", "ema"])
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    cfg = load_gan_config(args.config)
    for gname in args.generators:
        r = analyse(cfg, args.run_name, Path(args.checkpoint), gname == "ema", args.n, args.seed)
        print(json.dumps({k: r[k] for k in ("step", "generator", "diagonal_is_row_min",
                                            "synthetic_between_class_spectral_spread_dB",
                                            "real_between_class_spectral_spread_dB")}))
        print(json.dumps(r["device_probe"]["mean_pairwise_L1_between_classes"]),
              "device-probe real-val bal.acc:", r["device_probe"]["real_val_balanced_accuracy"])


if __name__ == "__main__":
    main()
