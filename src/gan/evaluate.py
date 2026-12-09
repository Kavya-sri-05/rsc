"""Preliminary GAN diagnostics: training curves, conditioning, diversity, mode collapse.

    python -m src.gan.evaluate --run-name <run> [--checkpoint checkpoints/gan/<run>/last.pt]

Real reference data come ONLY from the GAN-train and validation splits (never test).
Outputs (git-ignored) in runs/gan/<run>/eval_s<step>/:
    training_curves.png, spectrogram_comparison.png, mean_spectra.png, metrics.json,
    audio/<class>_<i>.wav (a few peak-normalised synthetic examples)

Feature space: per-band mean and std over time of a 64-band log-mel spectrogram (128-d),
plus scalar descriptors. These are fast, preliminary indicators, not a final quality metric.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..audio_utils import normalize_amplitude
from .train import configure_cache_dirs
from .utils import load_gan_config, project_path, write_json

N_MELS, N_FFT, HOP = 64, 1024, 512


# ----------------------------------------------------------------------------- features
def logmel(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    m = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(m, ref=1.0, top_db=None).astype(np.float32)


def features(x: np.ndarray, sr: int) -> tuple[np.ndarray, dict]:
    import librosa
    m = logmel(x, sr)
    vec = np.concatenate([m.mean(1), m.std(1)])
    s = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP))
    scal = {"rms": float(np.sqrt(np.mean(x ** 2))),
            "zcr": float(np.mean(librosa.feature.zero_crossing_rate(x, hop_length=HOP))),
            "centroid_hz": float(np.median(librosa.feature.spectral_centroid(S=s, sr=sr))),
            "flatness": float(np.median(librosa.feature.spectral_flatness(S=s)))}
    return vec, scal


def _feat_matrix(waves, sr):
    vecs, scal = zip(*(features(w, sr) for w in waves))
    return np.stack(vecs), pd.DataFrame(scal)


def _pairwise_mean(a: np.ndarray) -> float:
    d = np.sqrt(((a[:, None] - a[None]) ** 2).sum(-1))
    return float(d[np.triu_indices(len(a), 1)].mean())


def _nn_dist(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    d = np.sqrt(((q[:, None] - ref[None]) ** 2).sum(-1))
    return d.min(1)


# ----------------------------------------------------------------------------- plots
def plot_curves(log_csv: Path, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(log_csv)
    panels = [("Losses", ["d_loss", "g_loss"]), ("Wasserstein estimate", ["w_dist"]),
              ("Gradient penalty", ["gp"]), ("Critic input-grad norm (target 1)", ["d_input_grad_norm"]),
              ("Parameter grad norms", ["d_param_grad_norm", "g_param_grad_norm"]),
              ("Output level", ["fake_rms", "real_rms", "fake_sat_frac"]),
              ("Peak GPU memory (MB)", ["max_mem_alloc_mb", "max_mem_reserved_mb"]),
              ("Seconds / step", ["sec_per_step"])]
    fig, axes = plt.subplots(4, 2, figsize=(11, 11))
    for ax, (title, cols) in zip(axes.flat, panels):
        for col in cols:
            if col in df:
                ax.plot(df["step"], df[col], label=col, lw=1.2)
        if title.startswith("Critic input"):
            ax.axhline(1.0, color="grey", ls="--", lw=0.8)
        ax.set_title(title, fontsize=9); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        ax.set_xlabel("generator step", fontsize=8)
    fig.tight_layout(); fig.savefig(out_png, dpi=90); plt.close(fig)


def plot_spectrograms(real: dict, syn: dict, classes, sr, out_png: Path, n: int = 3) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(classes), 2 * n, figsize=(2.2 * 2 * n, 1.8 * len(classes)))
    for r, c in enumerate(classes):
        for j in range(n):
            for k, (src, name) in enumerate(((real, "real"), (syn, "syn"))):
                ax = axes[r, k * n + j]
                ax.imshow(logmel(src[c][j], sr), origin="lower", aspect="auto", cmap="magma")
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(f"{name} {j + 1}", fontsize=8)
                if k * n + j == 0:
                    ax.set_ylabel(c, fontsize=8)
    fig.suptitle("Log-mel spectrograms: real GAN-train (left) vs synthetic (right)", fontsize=9)
    fig.tight_layout(); fig.savefig(out_png, dpi=80); plt.close(fig)


def plot_mean_spectra(real_f: dict, syn_f: dict, classes, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(classes), figsize=(3.2 * len(classes), 2.8), sharey=True)
    for ax, c in zip(axes, classes):
        ax.plot(real_f[c][:, :N_MELS].mean(0), label="real")
        ax.plot(syn_f[c][:, :N_MELS].mean(0), label="synthetic")
        ax.set_title(c, fontsize=9); ax.set_xlabel("mel band", fontsize=8); ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean log-mel (dB)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_png, dpi=90); plt.close(fig)


# ----------------------------------------------------------------------------- main eval
def evaluate(cfg: dict, run_name: str, checkpoint: Path | None, n_syn: int, n_real: int,
             seed: int, n_audio: int, use_ema: bool = True) -> dict:
    configure_cache_dirs(cfg)
    import soundfile as sf
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .models import build_models
    from .splits import load_split

    run_dir = project_path(cfg["train"]["out_dir"]) / run_name
    checkpoint = checkpoint or project_path(cfg["train"]["ckpt_dir"]) / run_name / "last.pt"
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    mcfg, classes, sr = ck["config"], ck["classes"], int(ck["sr"])
    step = int(ck["step"])
    out = run_dir / f"eval_s{step:07d}_{'ema' if use_ema else 'raw'}"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    if (run_dir / "train_log.csv").exists():
        plot_curves(run_dir / "train_log.csv", out / "training_curves.png")

    # ---- real reference: GAN-train + validation only
    gan_train, val, summary = load_split(mcfg)
    if summary["source_manifest_sha256"] != ck["data_fingerprint"]["source_manifest_sha256"] \
            or summary["protocol"] != ck["data_fingerprint"]["protocol"]:
        raise RuntimeError("Split on disk differs from the one the checkpoint was trained on")
    root = project_path(mcfg["data"]["processed_root"])
    rng = np.random.default_rng(seed)

    def pick(df, c, n):
        sub = df[df["label_name"].eq(c)]
        idx = rng.choice(len(sub), min(n, len(sub)), replace=False)
        return [np.load(root / p).astype(np.float32) for p in sub["npy_path"].iloc[idx]]

    real_tr = {c: pick(gan_train, c, n_real) for c in classes}
    real_va = {c: pick(val, c, n_real) for c in classes}

    # ---- synthetic from the EMA generator
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g, _ = build_models(mcfg)
    g.load_state_dict(ck["generator_ema" if use_ema else "generator"]); g = g.to(dev).eval()
    gen = torch.Generator().manual_seed(seed)
    raw_syn, syn = {}, {}
    with torch.no_grad():
        for i, c in enumerate(classes):
            xs = []
            for b0 in range(0, n_syn, 8):
                b = min(8, n_syn - b0)
                z = torch.randn(b, g.latent_dim, generator=gen).to(dev)
                xs.append(g(z, torch.full((b,), i, device=dev)).squeeze(1).float().cpu().numpy())
            raw_syn[c] = np.concatenate(xs)
            syn[c] = [normalize_amplitude(x)[0] for x in raw_syn[c]]
        # same latent, different class -> how much does the class label change the output?
        z = torch.randn(16, g.latent_dim, generator=gen).to(dev)
        same_z = np.stack([g(z, torch.full((16,), i, device=dev)).squeeze(1).float().cpu().numpy()
                           for i in range(len(classes))])          # (C, 16, L)

    for c in classes:
        for j in range(min(n_audio, len(syn[c]))):
            sf.write(out / "audio" / f"{c}_{j:02d}.wav", syn[c][j], sr)

    # ---- features
    f_tr, s_tr, f_va, s_va, f_sy, s_sy = {}, {}, {}, {}, {}, {}
    for c in classes:
        f_tr[c], s_tr[c] = _feat_matrix(real_tr[c], sr)
        f_va[c], s_va[c] = _feat_matrix(real_va[c], sr)
        f_sy[c], s_sy[c] = _feat_matrix(syn[c], sr)

    def stack(fd):
        return (np.concatenate([fd[c] for c in classes]),
                np.concatenate([np.full(len(fd[c]), i) for i, c in enumerate(classes)]))

    Xtr, ytr = stack(f_tr); Xva, yva = stack(f_va); Xsy, ysy = stack(f_sy)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zva, Zsy = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xsy)

    def per_class(Z, y):
        return {c: Z[y == i] for i, c in enumerate(classes)}

    ztr, zva, zsy = per_class(Ztr, ytr), per_class(Zva, yva), per_class(Zsy, ysy)
    sz = np.stack([np.stack([features(x, sr)[0] for x in same_z[i]]) for i in range(len(classes))])
    sz = scaler.transform(sz.reshape(-1, sz.shape[-1])).reshape(len(classes), 16, -1)
    between_class_same_z = float(np.mean([np.linalg.norm(sz[i] - sz[j], axis=1).mean()
                                          for i in range(len(classes)) for j in range(i + 1, len(classes))]))
    within_class_diff_z = float(np.mean([_pairwise_mean(sz[i]) for i in range(len(classes))]))

    nn_syn = _nn_dist(Zsy, Ztr); nn_val = _nn_dist(Zva, Ztr)
    metrics = {
        "checkpoint": Path(checkpoint).as_posix(), "step": step, "protocol": summary["protocol"],
        "generator": "ema" if use_ema else "raw",
        "n_synthetic_per_class": n_syn, "n_real_per_class_max": n_real, "seed": seed,
        "conditioning": {
            "probe": "logistic regression on log-mel mean/std features, trained on real GAN-train",
            "balanced_acc_real_val": round(float(balanced_accuracy_score(yva, clf.predict(Xva))), 4),
            "balanced_acc_synthetic": round(float(balanced_accuracy_score(ysy, clf.predict(Xsy))), 4),
            "chance": round(1 / len(classes), 4),
            "confusion_synthetic(rows=intended)": confusion_matrix(ysy, clf.predict(Xsy)).tolist(),
            "same_z_between_class_dist": round(between_class_same_z, 4),
            "same_class_between_z_dist": round(within_class_diff_z, 4),
        },
        "diversity": {c: {"syn_mean_pairwise": round(_pairwise_mean(zsy[c]), 4),
                          "real_train_mean_pairwise": round(_pairwise_mean(ztr[c]), 4),
                          "ratio_syn_to_real": round(_pairwise_mean(zsy[c]) / _pairwise_mean(ztr[c]), 4)}
                      for c in classes},
        "memorisation": {"median_nn_dist_syn_to_train": round(float(np.median(nn_syn)), 4),
                         "median_nn_dist_val_to_train": round(float(np.median(nn_val)), 4),
                         "min_nn_dist_syn_to_train": round(float(nn_syn.min()), 4)},
        "fidelity_mean_feature_dist": {c: round(float(np.linalg.norm(zsy[c].mean(0) - ztr[c].mean(0))), 4)
                                       for c in classes},
        "reference_val_to_train_mean_feature_dist": {
            c: round(float(np.linalg.norm(zva[c].mean(0) - ztr[c].mean(0))), 4) for c in classes},
        "raw_generator_output": {c: {"rms_median": round(float(np.median(np.sqrt((raw_syn[c] ** 2).mean(1)))), 5),
                                     "peak_median": round(float(np.median(np.abs(raw_syn[c]).max(1))), 5),
                                     "sat_frac": round(float((np.abs(raw_syn[c]) > 0.99).mean()), 6)}
                                 for c in classes},
        "scalar_descriptors_median": {
            split: {c: {k: round(float(v), 4) for k, v in d[c].median().items()} for c in classes}
            for split, d in (("real_train", s_tr), ("real_val", s_va), ("synthetic", s_sy))},
    }
    write_json(out / "metrics.json", metrics)
    plot_spectrograms(real_tr, syn, classes, sr, out / "spectrogram_comparison.png")
    plot_mean_spectra(f_tr, f_sy, classes, out / "mean_spectra.png")
    metrics["output_dir"] = out.as_posix()
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Preliminary GAN diagnostics (train/val data only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--n-syn", type=int, default=64)
    ap.add_argument("--n-real", type=int, default=64)
    ap.add_argument("--n-audio", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--use-raw-generator", action="store_true")
    args = ap.parse_args()
    cfg = load_gan_config(args.config)
    m = evaluate(cfg, args.run_name, Path(args.checkpoint) if args.checkpoint else None,
                 args.n_syn, args.n_real, args.seed, args.n_audio, not args.use_raw_generator)
    import json
    print(json.dumps({k: v for k, v in m.items() if k != "scalar_descriptors_median"}, indent=1))


if __name__ == "__main__":
    main()
