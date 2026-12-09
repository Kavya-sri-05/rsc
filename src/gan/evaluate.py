"""GAN diagnostics: training curves, conditioning, diversity, spectra, temporal structure,
nearest-neighbour (memorisation) indicators.

    python -m src.gan.evaluate --run-name <run>                       # last.pt, raw + EMA
    python -m src.gan.evaluate --run-name <run> --all-steps           # every step_*.pt
    python -m src.gan.evaluate --run-name <run> --checkpoint <path> --generators raw

Real reference data come ONLY from the GAN-train and validation splits (never test).
Outputs (git-ignored): runs/gan/<run>/eval_s<step>_<raw|ema>/
    metrics.json, training_curves.png, spectrogram_comparison.png, mean_spectra.png,
    envelopes.png, synthetic_only_spectrograms.png, audio/<class>_<i>.wav

Probes
------
* Diagnostic log-Mel CNN (src/gan/diag_cnn.py) trained on real GAN-train, evaluated on real
  validation; its real-validation scores are reported next to every synthetic score.
* Logistic regression on log-Mel mean/std features (kept for comparison with the pilot).
None of these metrics alone establishes realism or absence of memorisation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..audio_utils import normalize_amplitude
from .train import configure_cache_dirs
from .utils import load_gan_config, project_path, write_json

N_MELS, N_FFT, HOP = 64, 1024, 512
ENV_HOP = 256                                   # 16 ms envelope frames


# ----------------------------------------------------------------------------- features
def logmel(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    m = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(m, ref=1.0, top_db=None).astype(np.float32)


def envelope(x: np.ndarray) -> np.ndarray:
    n = len(x) // ENV_HOP
    return np.sqrt((x[: n * ENV_HOP].reshape(n, ENV_HOP) ** 2).mean(1) + 1e-12)


def temporal_descriptors(x: np.ndarray, sr: int) -> dict:
    """Envelope modulation depth and periodicity (max autocorrelation at 0.25-4 s lags).

    Real ICBHI cycles are circularly padded to 8 s, so real samples are strongly periodic;
    a generator without breathing-cycle structure gives flat, aperiodic envelopes.
    """
    env = envelope(x)
    e = env - env.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = int(0.25 * sr / ENV_HOP), int(4.0 * sr / ENV_HOP)
    return {"env_modulation": float(env.std() / (env.mean() + 1e-12)),
            "env_periodicity": float(ac[lo:hi].max())}


def tonal_excess_db(x: np.ndarray, n_fft: int = 4096, width: int = 31) -> float:
    """Strength of stationary narrow-band lines ("horizontal bands"): mean of the top 1% of
    long-term log-spectrum bins above a median-filtered spectral floor, in dB."""
    from scipy.ndimage import median_filter
    n = len(x) // n_fft
    frames = x[: n * n_fft].reshape(n, n_fft) * np.hanning(n_fft)
    p = 10 * np.log10((np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(0) + 1e-12)
    excess = p - median_filter(p, size=width, mode="nearest")
    return float(np.sort(excess)[-max(1, len(excess) // 100):].mean())


def features(x: np.ndarray, sr: int) -> tuple[np.ndarray, dict]:
    import librosa
    m = logmel(x, sr)
    vec = np.concatenate([m.mean(1), m.std(1)])
    s = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP))
    scal = {"rms": float(np.sqrt(np.mean(x ** 2))),
            "zcr": float(np.mean(librosa.feature.zero_crossing_rate(x, hop_length=HOP))),
            "centroid_hz": float(np.median(librosa.feature.spectral_centroid(S=s, sr=sr))),
            "flatness": float(np.median(librosa.feature.spectral_flatness(S=s))),
            "tonal_excess_db": tonal_excess_db(x),
            **temporal_descriptors(x, sr)}
    return vec, scal


def _feat_matrix(waves, sr):
    vecs, scal = zip(*(features(w, sr) for w in waves))
    return np.stack(vecs), pd.DataFrame(scal)


def _pairwise_mean(a: np.ndarray) -> float:
    d = np.sqrt(((a[:, None] - a[None]) ** 2).sum(-1))
    return float(d[np.triu_indices(len(a), 1)].mean())


def _nn_dist(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.sqrt(((q[:, None] - ref[None]) ** 2).sum(-1)).min(1)


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():                     # near-singular covariances
        eps = np.eye(len(s1)) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


# ----------------------------------------------------------------------------- plots
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_curves(log_csv: Path, out_png: Path) -> None:
    plt = _plt()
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


def _spec_grid(rows: list[tuple[str, list]], sr, out_png: Path, title: str, n: int) -> None:
    plt = _plt()
    fig, axes = plt.subplots(len(rows), n, figsize=(2.6 * n, 1.6 * len(rows)), squeeze=False)
    for r, (label, waves) in enumerate(rows):
        for j in range(n):
            ax = axes[r, j]
            if j < len(waves):
                ax.imshow(logmel(waves[j], sr), origin="lower", aspect="auto", cmap="magma")
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(label, fontsize=7)
    fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(out_png, dpi=75); plt.close(fig)


def plot_mean_spectra(real_f: dict, syn_f: dict, classes, out_png: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, len(classes), figsize=(3.2 * len(classes), 2.8), sharey=True)
    for ax, c in zip(axes, classes):
        ax.plot(real_f[c][:, :N_MELS].mean(0), label="real GAN-train")
        ax.plot(syn_f[c][:, :N_MELS].mean(0), label="synthetic")
        ax.set_title(c, fontsize=9); ax.set_xlabel("mel band", fontsize=8); ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean log-mel (dB)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out_png, dpi=90); plt.close(fig)


def plot_envelopes(syn: dict, classes, sr, out_png: Path, n: int = 3) -> None:
    """Synthetic waveforms + RMS envelopes (synthetic only; no real recordings plotted)."""
    plt = _plt()
    fig, axes = plt.subplots(len(classes), n, figsize=(3.4 * n, 1.6 * len(classes)), squeeze=False)
    t = np.arange(len(syn[classes[0]][0])) / sr
    for r, c in enumerate(classes):
        for j in range(n):
            ax = axes[r, j]
            x = syn[c][j]
            ax.plot(t, x, lw=0.3, color="tab:blue")
            env = envelope(x)
            ax.plot((np.arange(len(env)) + 0.5) * ENV_HOP / sr, env, color="tab:red", lw=1)
            ax.set_ylim(-1, 1); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(c, fontsize=8)
            if r < len(classes) - 1:
                ax.set_xticks([])
    fig.suptitle("Synthetic waveforms (blue) and RMS envelopes (red)", fontsize=9)
    fig.tight_layout(); fig.savefig(out_png, dpi=75); plt.close(fig)


# ----------------------------------------------------------------------------- references
class RealReference:
    """Real GAN-train / validation samples and their features, computed once per process."""

    def __init__(self, cfg: dict, n_real: int, seed: int, diag):
        from .splits import load_split
        self.cfg = cfg
        self.classes, self.sr = list(cfg["data"]["classes"]), int(cfg["data"]["sr"])
        gan_train, val, self.summary = load_split(cfg)
        root = project_path(cfg["data"]["processed_root"])
        rng = np.random.default_rng(seed)

        def pick(df, c):
            sub = df[df["label_name"].eq(c)]
            idx = rng.choice(len(sub), min(n_real, len(sub)), replace=False)
            return [np.load(root / p).astype(np.float32) for p in sub["npy_path"].iloc[idx]]

        self.tr = {c: pick(gan_train, c) for c in self.classes}
        self.va = {c: pick(val, c) for c in self.classes}
        self.f_tr, self.s_tr, self.f_va, self.s_va = {}, {}, {}, {}
        for c in self.classes:
            self.f_tr[c], self.s_tr[c] = _feat_matrix(self.tr[c], self.sr)
            self.f_va[c], self.s_va[c] = _feat_matrix(self.va[c], self.sr)
        self.diag = diag
        if diag is not None:
            self.e_tr = {c: diag.embed(self.tr[c]) for c in self.classes}
            self.e_va = {c: diag.embed(self.va[c]) for c in self.classes}


# ----------------------------------------------------------------------------- evaluation
def evaluate_checkpoint(cfg: dict, ref: RealReference, run_dir: Path, checkpoint: Path,
                        use_ema: bool, n_syn: int, seed: int, n_audio: int,
                        out_suffix: str = "") -> dict:
    import soundfile as sf
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .diag_cnn import classification_metrics
    from .models import build_models

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    mcfg, classes, sr, step = ck["config"], ck["classes"], int(ck["sr"]), int(ck["step"])
    if ref.summary["source_manifest_sha256"] != ck["data_fingerprint"]["source_manifest_sha256"] \
            or ref.summary["protocol"] != ck["data_fingerprint"]["protocol"]:
        raise RuntimeError("Reference split differs from the one the checkpoint was trained on")
    tag = "ema" if use_ema else "raw"
    out = run_dir / f"eval_s{step:07d}_{tag}{'_' + out_suffix if out_suffix else ''}"
    if out_suffix and (out / "metrics.json").exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite (choose another --out-suffix)")
    (out / "audio").mkdir(parents=True, exist_ok=True)
    if (run_dir / "train_log.csv").exists():
        plot_curves(run_dir / "train_log.csv", out / "training_curves.png")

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
        n_swap = 32
        z = torch.randn(n_swap, g.latent_dim, generator=gen).to(dev)
        same_z = [[normalize_amplitude(x)[0] for x in
                   g(z, torch.full((n_swap,), i, device=dev)).squeeze(1).float().cpu().numpy()]
                  for i in range(len(classes))]
    del g
    for c in classes:
        for j in range(min(n_audio, len(syn[c]))):
            sf.write(out / "audio" / f"{c}_{j:02d}.wav", syn[c][j], sr)

    f_sy, s_sy = {}, {}
    for c in classes:
        f_sy[c], s_sy[c] = _feat_matrix(syn[c], sr)

    def stack(fd):
        return (np.concatenate([fd[c] for c in classes]),
                np.concatenate([np.full(len(fd[c]), i) for i, c in enumerate(classes)]))

    Xtr, ytr = stack(ref.f_tr); Xva, yva = stack(ref.f_va); Xsy, ysy = stack(f_sy)
    scaler = StandardScaler().fit(Xtr)
    Zsy = scaler.transform(Xsy); Ztr = scaler.transform(Xtr); Zva = scaler.transform(Xva)
    zsy = {c: Zsy[ysy == i] for i, c in enumerate(classes)}
    ztr = {c: Ztr[ytr == i] for i, c in enumerate(classes)}
    zva = {c: Zva[yva == i] for i, c in enumerate(classes)}
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    logit.fit(Xtr, ytr)

    m: dict = {"checkpoint": Path(checkpoint).as_posix(), "step": step, "generator": tag,
               "protocol": ref.summary["protocol"], "model_config": mcfg["model"],
               "n_synthetic_per_class": n_syn, "seed": seed}

    # ---------------- conditioning (diagnostic CNN; real-validation reference alongside)
    if ref.diag is not None:
        diag = ref.diag
        p_sy = np.concatenate([diag.predict_proba(syn[c]) for c in classes])
        p_va = np.concatenate([diag.predict_proba(ref.va[c]) for c in classes])
        y_va_e = np.concatenate([np.full(len(ref.va[c]), i) for i, c in enumerate(classes)])
        pred_sw = np.stack([diag.predict_proba(same_z[i]).argmax(1) for i in range(len(classes))])
        m["cnn_conditioning"] = {
            "real_val": classification_metrics(y_va_e, p_va.argmax(1), classes),
            "synthetic": classification_metrics(ysy, p_sy.argmax(1), classes),
            "synthetic_mean_prob_intended": round(float(p_sy[np.arange(len(ysy)), ysy].mean()), 4),
            "synthetic_pred_distribution": {c: round(float((p_sy.argmax(1) == i).mean()), 4)
                                            for i, c in enumerate(classes)},
            "label_swap_same_z": {
                "frac_pred_equals_intended": round(float(
                    (pred_sw == np.arange(len(classes))[:, None]).mean()), 4),
                "mean_unique_preds_per_z": round(float(np.mean(
                    [len(set(pred_sw[:, k])) for k in range(pred_sw.shape[1])])), 4)},
        }
        e_sy = {c: diag.embed(syn[c]) for c in classes}
        all_tr = np.concatenate([ref.e_tr[c] for c in classes])
        all_va = np.concatenate([ref.e_va[c] for c in classes])
        all_sy = np.concatenate([e_sy[c] for c in classes])
        nn_sy, nn_va = _nn_dist(all_sy, all_tr), _nn_dist(all_va, all_tr)
        m["cnn_embedding"] = {
            "diversity_ratio_syn_to_real_train": {
                c: round(_pairwise_mean(e_sy[c]) / max(_pairwise_mean(ref.e_tr[c]), 1e-9), 4)
                for c in classes},
            "frechet_all_classes": {"syn_vs_train": round(frechet_distance(all_sy, all_tr), 3),
                                    "real_val_vs_train": round(frechet_distance(all_va, all_tr), 3)},
            "nn_dist_to_train": {"syn_median": round(float(np.median(nn_sy)), 4),
                                 "syn_p05": round(float(np.quantile(nn_sy, 0.05)), 4),
                                 "real_val_median": round(float(np.median(nn_va)), 4),
                                 "real_val_p05": round(float(np.quantile(nn_va, 0.05)), 4)},
        }

    # ---------------- logistic probe (pilot comparability)
    m["logistic_probe"] = {
        "balanced_acc_real_val": round(float(balanced_accuracy_score(yva, logit.predict(Xva))), 4),
        "balanced_acc_synthetic": round(float(balanced_accuracy_score(ysy, logit.predict(Xsy))), 4)}

    # ---------------- diversity / fidelity / memorisation in log-mel feature space
    m["logmel_features"] = {
        "diversity_ratio_syn_to_real_train": {
            c: round(_pairwise_mean(zsy[c]) / _pairwise_mean(ztr[c]), 4) for c in classes},
        "class_mean_dist_syn_to_train": {
            c: round(float(np.linalg.norm(zsy[c].mean(0) - ztr[c].mean(0))), 4) for c in classes},
        "class_mean_dist_val_to_train": {
            c: round(float(np.linalg.norm(zva[c].mean(0) - ztr[c].mean(0))), 4) for c in classes},
        "nn_dist_to_train_median": {"syn": round(float(np.median(_nn_dist(Zsy, Ztr))), 4),
                                    "real_val": round(float(np.median(_nn_dist(Zva, Ztr))), 4)},
    }
    m["raw_generator_output"] = {c: {
        "rms_median": round(float(np.median(np.sqrt((raw_syn[c] ** 2).mean(1)))), 5),
        "peak_median": round(float(np.median(np.abs(raw_syn[c]).max(1))), 5),
        "sat_frac": round(float((np.abs(raw_syn[c]) > 0.99).mean()), 6)} for c in classes}
    m["descriptors_median"] = {
        split: {k: round(float(pd.concat([d[c] for c in classes])[k].median()), 4)
                for k in ("centroid_hz", "flatness", "zcr", "env_modulation", "env_periodicity",
                          "tonal_excess_db")}
        for split, d in (("real_train", ref.s_tr), ("real_val", ref.s_va), ("synthetic", s_sy))}

    write_json(out / "metrics.json", m)
    _spec_grid([(f"real {c}", ref.tr[c]) for c in classes] + [(f"syn {c}", syn[c]) for c in classes],
               sr, out / "spectrogram_comparison.png",
               "Log-mel: real GAN-train (top 4 rows) vs synthetic (bottom 4 rows)", 4)
    _spec_grid([(c, syn[c]) for c in classes], sr, out / "synthetic_only_spectrograms.png",
               f"Synthetic only ({tag} G, step {step})", 4)
    plot_mean_spectra(ref.f_tr, f_sy, classes, out / "mean_spectra.png")
    plot_envelopes(syn, classes, sr, out / "envelopes.png")
    m["output_dir"] = out.as_posix()
    return m


def headline(m: dict) -> dict:
    """Compact one-line summary used for comparisons."""
    h = {"step": m["step"], "gen": m["generator"]}
    if "cnn_conditioning" in m:
        cc, ce = m["cnn_conditioning"], m["cnn_embedding"]
        h |= {"cnn_balacc_syn": cc["synthetic"]["balanced_accuracy"],
              "cnn_f1_syn": cc["synthetic"]["macro_f1"],
              "cnn_balacc_realval": cc["real_val"]["balanced_accuracy"],
              "p_intended": cc["synthetic_mean_prob_intended"],
              "swap_match": cc["label_swap_same_z"]["frac_pred_equals_intended"],
              "cnn_div_ratio": round(float(np.mean(list(ce["diversity_ratio_syn_to_real_train"].values()))), 3),
              "fd_syn": ce["frechet_all_classes"]["syn_vs_train"],
              "fd_val": ce["frechet_all_classes"]["real_val_vs_train"],
              "nn_syn_med": ce["nn_dist_to_train"]["syn_median"],
              "nn_val_med": ce["nn_dist_to_train"]["real_val_median"]}
    lm = m["logmel_features"]
    d = m["descriptors_median"]
    h |= {"mel_div_ratio": round(float(np.mean(list(lm["diversity_ratio_syn_to_real_train"].values()))), 3),
          "env_period_syn": d["synthetic"]["env_periodicity"],
          "env_period_real": d["real_train"]["env_periodicity"],
          "env_mod_syn": d["synthetic"]["env_modulation"],
          "env_mod_real": d["real_train"]["env_modulation"],
          "tonal_db_syn": d["synthetic"].get("tonal_excess_db"),
          "tonal_db_real": d["real_train"].get("tonal_excess_db"),
          "centroid_syn": d["synthetic"]["centroid_hz"],
          "centroid_real": d["real_train"]["centroid_hz"]}
    return h


def evaluate(cfg: dict, run_name: str, checkpoints: list[Path], generators=("raw", "ema"),
             n_syn: int = 64, n_real: int = 64, seed: int = 123, n_audio: int = 4,
             ref: RealReference | None = None, out_suffix: str = "") -> list[dict]:
    configure_cache_dirs(cfg)
    from .diag_cnn import diag_dir, load_diag_classifier
    protocol = cfg["data"]["protocol"]
    diag = load_diag_classifier(cfg, protocol) if (diag_dir(cfg, protocol) / "diag_cnn.pt").exists() \
        else None
    ref = ref or RealReference(cfg, n_real, seed, diag)
    run_dir = project_path(cfg["train"]["out_dir"]) / run_name
    results = []
    for ckpt in checkpoints:
        for gname in generators:
            mm = evaluate_checkpoint(cfg, ref, run_dir, Path(ckpt), gname == "ema", n_syn, seed,
                                     n_audio, out_suffix)
            results.append(mm)
            print(json.dumps(headline(mm)))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="GAN diagnostics (GAN-train/validation data only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--all-steps", action="store_true", help="evaluate every step_*.pt")
    ap.add_argument("--generators", nargs="+", default=["raw", "ema"], choices=["raw", "ema"])
    ap.add_argument("--use-raw-generator", action="store_true", help="same as --generators raw")
    ap.add_argument("--n-syn", type=int, default=64)
    ap.add_argument("--n-real", type=int, default=64)
    ap.add_argument("--n-audio", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out-suffix", default="", help="write eval_s<step>_<gen>_<suffix>/ (never overwritten)")
    args = ap.parse_args()
    cfg = load_gan_config(args.config, args.set)
    ckdir = project_path(cfg["train"]["ckpt_dir"]) / args.run_name
    if args.checkpoint:
        cks = [Path(args.checkpoint)]
    elif args.all_steps:
        cks = sorted(ckdir.glob("step_*.pt"))
    else:
        cks = [ckdir / "last.pt"]
    gens = ["raw"] if args.use_raw_generator else args.generators
    evaluate(cfg, args.run_name, cks, gens, args.n_syn, args.n_real, args.seed, args.n_audio,
             out_suffix=args.out_suffix)


if __name__ == "__main__":
    main()
