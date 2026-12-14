"""Evaluate the conditional spectrogram GAN against real audio AND Griffin-Lim reconstructions
of real audio (no test data; aggregate output only).

    python -m src.specgan.evaluate --run-name specgan_pilot --criteria-only     # before training
    python -m src.specgan.evaluate --run-name specgan_pilot --checkpoint checkpoints/specgan/specgan_pilot/step_0000500.pt

Reference sets (seeded, class-stratified, up to n per class):
    real_train      original GAN-train cycles       (what memorisation would copy)
    real_train_gl   the same cycles -> log-spectrogram -> Griffin-Lim  (the GAN's ceiling)
    real_val / real_val_gl   held-out validation patients, original and reconstructed
Synthetic: generator tensor -> Griffin-Lim -> peak normalisation (identical inversion path).

Pre-registered criteria (written by --criteria-only before training; never overwritten) are
derived from the measured real distributions; see ``build_criteria``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..gan.evaluate import _feat_matrix, _nn_dist, _pairwise_mean, frechet_distance
from ..gan.train import configure_cache_dirs
from ..gan.utils import keep_system_awake, project_path, write_json
from .recon_feasibility import crackle_proxies, wheeze_tonality_db
from .train import load_config, save_tensor_grid

DESCRIPTORS = ["env_periodicity", "env_modulation", "centroid_hz", "wheeze_tonality_db",
               "band_kurtosis", "transient_rate_hz"]


def descriptors(waves, sr) -> dict[str, np.ndarray]:
    vec, scal = _feat_matrix(waves, sr)                     # log-mel stats + scalar descriptors
    cr = [crackle_proxies(w, sr) for w in waves]
    out = {"logmel_vec": vec,
           "env_periodicity": scal["env_periodicity"].to_numpy(),
           "env_modulation": scal["env_modulation"].to_numpy(),
           "centroid_hz": scal["centroid_hz"].to_numpy(),
           "tonal_excess_db": scal["tonal_excess_db"].to_numpy(),
           "wheeze_tonality_db": np.array([wheeze_tonality_db(w, sr) for w in waves]),
           "band_kurtosis": np.array([c["band_kurtosis"] for c in cr]),
           "transient_rate_hz": np.array([c["transient_rate_hz"] for c in cr])}
    return out


def _mean_logspec(t) -> np.ndarray:
    """(N, 1, F, T) GAN tensors -> (N, F) time-averaged normalised log-magnitude."""
    return t.float().mean(-1).squeeze(1).cpu().numpy()


class Reference:
    """Real reference sets with descriptors, CNN outputs and mean log-spectra."""

    def __init__(self, cfg: dict, n_per_class: int = 48, seed: int = 42):
        import torch
        from ..gan.diag_cnn import load_diag_classifier
        from ..gan.splits import load_split
        from .models import spec_config
        from .spectral import gan_to_waveform, stft, waveform_to_gan

        if cfg["data"].get("dataset", "icbhi") != "icbhi":
            raise NotImplementedError(
                "quality evaluation uses the frozen ICBHI diagnostic CNN and ICBHI-calibrated "
                "criteria; a SPRSound diagnostic classifier and pre-registered SPRSound criteria "
                "(trained/derived on SPRSound GAN-train/val only) are required first")
        self.cfg, self.classes, self.sr = cfg, list(cfg["data"]["classes"]), int(cfg["data"]["sr"])
        self.sc, self.gl_iters = spec_config(cfg), int(cfg["spec"]["gl_iters"])
        gan_train, val, self.summary = load_split(cfg)
        root = project_path(cfg["data"]["processed_root"])
        rng = np.random.default_rng(seed)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # frozen diagnostic CNN trained once for the waveform GAN (runs/gan/diag_cnn/...)
        dcfg = {**cfg, "train": {**cfg["train"], "out_dir": cfg.get("eval", {}).get("diag_cnn_out_dir", "runs/gan")}}
        self.diag = load_diag_classifier(dcfg, "strict")
        self.sets, self.y, self.desc, self.prob, self.emb, self.mspec = {}, {}, {}, {}, {}, {}
        clip = {"frac_bins_at_floor": [], "max_norm_value": [], "max_abs_stft_over_bound": []}
        for split, df in (("train", gan_train), ("val", val)):
            idx = []
            for c in self.classes:
                pos = np.flatnonzero(df["label_name"].to_numpy() == c)
                idx.extend(rng.permutation(pos)[:n_per_class].tolist())
            sub = df.iloc[sorted(idx)]
            x = np.stack([np.load(root / p).astype(np.float32) for p in sub["npy_path"]])
            y = np.array([self.classes.index(c) for c in sub["label_name"]])
            gl, ms = [], []
            for i in range(0, len(x), 16):
                xt = torch.from_numpy(x[i:i + 16]).to(dev)
                mag = stft(xt, self.sc).abs()
                clip["frac_bins_at_floor"] += (mag <= self.sc.floor).float().mean((1, 2)).tolist()
                clip["max_abs_stft_over_bound"] += (mag.amax((1, 2)) / (self.sc.n_fft / 2)).tolist()
                t = waveform_to_gan(xt, self.sc)
                clip["max_norm_value"] += t.amax((1, 2, 3)).tolist()
                ms.append(_mean_logspec(t))
                gl.append(gan_to_waveform(t, self.sc, self.gl_iters).cpu().numpy())
            gl = np.concatenate(gl)
            for name, w in ((f"real_{split}", x), (f"real_{split}_gl", gl)):
                self._add(name, w, y)
            self.mspec[f"real_{split}"] = np.concatenate(ms)
        self.log_norm_check = {k: {"median": float(np.median(v)), "max": float(np.max(v))}
                               for k, v in clip.items()}

    def _add(self, name, w, y):
        self.sets[name], self.y[name] = w, y
        self.desc[name] = descriptors(w, self.sr)
        self.prob[name] = self.diag.predict_proba(w)
        self.emb[name] = self.diag.embed(w)


def build_criteria(ref: Reference) -> dict:
    """Thresholds fixed before training, from the real (Griffin-Lim) reference distributions."""
    from ..gan.diag_cnn import classification_metrics
    cl = ref.classes
    rng_ = {}
    for ci, c in enumerate(cl):
        m = ref.y["real_train_gl"] == ci
        rng_[c] = {k: [round(float(np.quantile(ref.desc["real_train_gl"][k][m], 0.10)), 4),
                       round(float(np.quantile(ref.desc["real_train_gl"][k][m], 0.90)), 4)]
                   for k in DESCRIPTORS}
    val_nn = _nn_dist(ref.emb["real_val_gl"], ref.emb["real_train"])
    fd_ref = frechet_distance(ref.emb["real_val_gl"], ref.emb["real_train_gl"])
    cnn_val = classification_metrics(ref.y["real_val"], ref.prob["real_val"].argmax(1), cl)
    cnn_val_gl = classification_metrics(ref.y["real_val_gl"], ref.prob["real_val_gl"].argmax(1), cl)
    return {
        "C1_conditioning": {"cnn_balanced_accuracy_min": 0.35, "label_swap_match_min": 0.35,
                            "reference_real_val": cnn_val["balanced_accuracy"],
                            "reference_real_val_gl": cnn_val_gl["balanced_accuracy"],
                            "chance": 0.25},
        "C2_diversity": {"min_class_ratio_logmel": 0.5, "min_class_ratio_cnn_embedding": 0.5,
                         "denominator": "within-class mean pairwise distance of real_train_gl"},
        "C3_descriptors": {"rule": "synthetic class median inside real_train_gl class [p10, p90]",
                           "min_pass_fraction": 0.8, "descriptors": DESCRIPTORS, "ranges": rng_},
        "C4_memorisation": {"nn_threshold_real_val_gl_p05": round(float(np.quantile(val_nn, 0.05)), 4),
                            "max_frac_synthetic_below": 0.10,
                            "space": "diagnostic-CNN embedding, NN in real_train (original)"},
        "C5_fidelity": {"max_fd_ratio": 3.0, "fd_real_val_gl_vs_train_gl": round(fd_ref, 3),
                        "space": "diagnostic-CNN embedding, all classes"},
        "C6_stability": {"finite_training_log": True, "min_fake_tensor_std": 0.05},
        "decision": "suitable for minority-class synthesis only if C1-C6 all pass at the final "
                    "pilot checkpoint; diagnostic CNN is weak (real-val balanced acc ~0.46), so "
                    "C1 is necessary, not sufficient, and listening is still required",
    }


def _ratio_div(a: np.ndarray, b: np.ndarray) -> float:
    return _pairwise_mean(a) / max(_pairwise_mean(b), 1e-9)


def generate_tensors(g, z, y, chunk: int = 4):
    """Generator forward in small chunks (a fp32 batch of 32 needs ~4 GB). G is in eval mode, so
    samples do not depend on the chunk size. Returns a CPU float32 tensor."""
    import torch
    with torch.no_grad():
        return torch.cat([g(z[i:i + chunk], y[i:i + chunk]).float().cpu()
                          for i in range(0, len(z), chunk)])


def evaluate_checkpoint(ref: Reference, criteria: dict, checkpoint: Path, run_dir: Path,
                        use_ema: bool = True, n_syn: int = 48, seed: int = 123,
                        n_audio: int = 4) -> dict:
    import soundfile as sf
    import torch
    from ..gan.diag_cnn import classification_metrics
    from .models import build_models
    from .spectral import gan_to_waveform

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if ck["data_fingerprint"]["source_manifest_sha256"] != ref.summary["source_manifest_sha256"]:
        raise RuntimeError("reference split differs from the checkpoint's training split")
    step, tag, cl, sr = int(ck["step"]), "ema" if use_ema else "raw", ref.classes, ref.sr
    out = run_dir / f"eval_s{step:07d}_{tag}"
    if (out / "metrics.json").exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite")
    (out / "audio").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g, _ = build_models(ck["config"])
    g.load_state_dict(ck["generator_ema" if use_ema else "generator"]); g = g.to(dev).eval()
    gen = torch.Generator().manual_seed(seed)
    tens, waves, ys = [], [], []
    with torch.no_grad():
        for ci in range(len(cl)):
            for b0 in range(0, n_syn, 16):
                b = min(16, n_syn - b0)
                t = generate_tensors(g, torch.randn(b, g.latent_dim, generator=gen).to(dev),
                                     torch.full((b,), ci, device=dev))
                tens.append(t); ys += [ci] * b
                waves.append(gan_to_waveform(t.to(dev), ref.sc, ref.gl_iters).cpu().numpy())
        n_sw = 32
        z = torch.randn(n_sw, g.latent_dim, generator=gen).to(dev)
        swap = [gan_to_waveform(generate_tensors(g, z, torch.full((n_sw,), ci, device=dev)).to(dev),
                                ref.sc, ref.gl_iters).cpu().numpy() for ci in range(len(cl))]
    del g
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    tens, x, y = torch.cat(tens), np.concatenate(waves), np.array(ys)
    fmt = {"shape": list(x.shape), "dtype": str(x.dtype), "finite": bool(np.isfinite(x).all()),
           "peak_abs_max_dev_from_1": float(np.abs(np.abs(x).max(1) - 1).max())}
    ds = descriptors(x, sr)
    pr, em = ref.diag.predict_proba(x), ref.diag.embed(x)
    pred_sw = np.stack([ref.diag.predict_proba(s).argmax(1) for s in swap])

    m: dict = {"checkpoint": Path(checkpoint).as_posix(), "step": step, "generator": tag,
               "n_synthetic_per_class": n_syn, "seed": seed, "format": fmt,
               "log_norm_check_real": ref.log_norm_check}
    # ------------------------------------------------ conditioning
    m["cnn"] = {name: classification_metrics(ref.y[name], ref.prob[name].argmax(1), cl)
                for name in ("real_val", "real_val_gl")}
    m["cnn"]["synthetic"] = classification_metrics(y, pr.argmax(1), cl)
    m["cnn"]["synthetic_pred_distribution"] = {c: round(float((pr.argmax(1) == i).mean()), 4)
                                               for i, c in enumerate(cl)}
    m["label_swap"] = {"frac_pred_equals_intended": round(float(
        (pred_sw == np.arange(len(cl))[:, None]).mean()), 4),
        "mean_unique_preds_per_z": round(float(np.mean([len(set(pred_sw[:, k]))
                                                         for k in range(pred_sw.shape[1])])), 4)}
    # ------------------------------------------------ diversity (vs real_train_gl and real_train)
    mu = ref.desc["real_train_gl"]["logmel_vec"].mean(0)
    sd = ref.desc["real_train_gl"]["logmel_vec"].std(0) + 1e-6
    z_ = lambda v: (v - mu) / sd                                         # noqa: E731
    div = {}
    for ci, c in enumerate(cl):
        s, r_gl, r = y == ci, ref.y["real_train_gl"] == ci, ref.y["real_train"] == ci
        div[c] = {"logmel_vs_real_gl": round(_ratio_div(z_(ds["logmel_vec"][s]),
                                                        z_(ref.desc["real_train_gl"]["logmel_vec"][r_gl])), 4),
                  "logmel_vs_real": round(_ratio_div(z_(ds["logmel_vec"][s]),
                                                     z_(ref.desc["real_train"]["logmel_vec"][r])), 4),
                  "cnn_vs_real_gl": round(_ratio_div(em[s], ref.emb["real_train_gl"][r_gl]), 4),
                  "cnn_vs_real": round(_ratio_div(em[s], ref.emb["real_train"][r]), 4)}
    m["diversity_ratio"] = div
    # ------------------------------------------------ descriptors per class
    dd = {}
    for ci, c in enumerate(cl):
        s = y == ci
        dd[c] = {}
        for k in DESCRIPTORS + ["tonal_excess_db"]:
            row = {"synthetic": round(float(np.median(ds[k][s])), 4)}
            for name in ("real_train", "real_train_gl", "real_val", "real_val_gl"):
                row[name] = round(float(np.median(ref.desc[name][k][ref.y[name] == ci])), 4)
            dd[c][k] = row
    m["descriptor_medians"] = dd
    # class contrasts (class median - Normal median): same sign as real_train_gl?
    m["class_contrast_sign_agreement"] = {
        k: {c: bool(np.sign(dd[c][k]["synthetic"] - dd[cl[0]][k]["synthetic"])
                    == np.sign(dd[c][k]["real_train_gl"] - dd[cl[0]][k]["real_train_gl"]))
            for c in cl[1:]} for k in DESCRIPTORS}
    # ------------------------------------------------ spectral distribution (normalised log-mag)
    ms = _mean_logspec(tens)
    span = np.log(ref.sc.n_fft / 2) - np.log(ref.sc.floor)                  # tensor unit -> dB
    to_db = 20 / np.log(10) * span / 2
    m["mean_spectrum_dist_db"] = {c: {
        "synthetic_vs_train": round(float(np.abs(ms[y == ci].mean(0) - ref.mspec["real_train"][
            ref.y["real_train"] == ci].mean(0)).mean() * to_db), 3),
        "real_val_vs_train": round(float(np.abs(ref.mspec["real_val"][ref.y["real_val"] == ci].mean(0)
                                                - ref.mspec["real_train"][ref.y["real_train"] == ci].mean(0)).mean() * to_db), 3)}
        for ci, c in enumerate(cl)}
    # ------------------------------------------------ fidelity + memorisation
    fd = {"synthetic_vs_train": frechet_distance(em, ref.emb["real_train"]),
          "synthetic_vs_train_gl": frechet_distance(em, ref.emb["real_train_gl"]),
          "real_val_vs_train": frechet_distance(ref.emb["real_val"], ref.emb["real_train"]),
          "real_val_gl_vs_train_gl": frechet_distance(ref.emb["real_val_gl"], ref.emb["real_train_gl"])}
    m["frechet_cnn_embedding"] = {k: round(v, 3) for k, v in fd.items()}
    nn_s = _nn_dist(em, ref.emb["real_train"])
    nn_v = _nn_dist(ref.emb["real_val_gl"], ref.emb["real_train"])
    thr = criteria["C4_memorisation"]["nn_threshold_real_val_gl_p05"]
    m["memorisation"] = {"nn_to_train_median_synthetic": round(float(np.median(nn_s)), 4),
                         "nn_to_train_median_real_val_gl": round(float(np.median(nn_v)), 4),
                         "frac_synthetic_below_threshold": round(float((nn_s < thr).mean()), 4),
                         "threshold": thr}
    # ------------------------------------------------ criteria
    c = criteria
    c3 = [c["C3_descriptors"]["ranges"][cn][k][0] <= dd[cn][k]["synthetic"] <= c["C3_descriptors"]["ranges"][cn][k][1]
          for cn in cl for k in DESCRIPTORS]
    log = run_dir / "train_log.csv"
    stab = True
    fake_std = None
    if log.exists():
        import pandas as pd
        lg = pd.read_csv(log); lg = lg[lg["step"] <= step]
        stab = bool(np.isfinite(lg.select_dtypes("number").to_numpy()).all())
        fake_std = float(lg["fake_std"].tail(5).mean())
    gates = {
        "C1_conditioning": m["cnn"]["synthetic"]["balanced_accuracy"] >= c["C1_conditioning"]["cnn_balanced_accuracy_min"]
        and m["label_swap"]["frac_pred_equals_intended"] >= c["C1_conditioning"]["label_swap_match_min"],
        "C2_diversity": min(v["logmel_vs_real_gl"] for v in div.values()) >= c["C2_diversity"]["min_class_ratio_logmel"]
        and min(v["cnn_vs_real_gl"] for v in div.values()) >= c["C2_diversity"]["min_class_ratio_cnn_embedding"],
        "C3_descriptors": float(np.mean(c3)) >= c["C3_descriptors"]["min_pass_fraction"],
        "C4_memorisation": m["memorisation"]["frac_synthetic_below_threshold"] <= c["C4_memorisation"]["max_frac_synthetic_below"],
        "C5_fidelity": fd["synthetic_vs_train_gl"] <= c["C5_fidelity"]["max_fd_ratio"] * c["C5_fidelity"]["fd_real_val_gl_vs_train_gl"],
        "C6_stability": stab and fake_std is not None and fake_std >= c["C6_stability"]["min_fake_tensor_std"],
    }
    m["criteria_result"] = {"C3_pass_fraction": round(float(np.mean(c3)), 3),
                            "C3_failed": [f"{cn}:{k}" for (cn, k), ok in
                                          zip([(cn, k) for cn in cl for k in DESCRIPTORS], c3) if not ok],
                            "fake_tensor_std_last50": fake_std,
                            **{k: bool(v) for k, v in gates.items()},
                            "all_pass": bool(all(gates.values()))}
    write_json(out / "metrics.json", m)

    # ------------------------------------------------ local artefacts (gitignored)
    for ci, cn in enumerate(cl):
        for j, i in enumerate(np.flatnonzero(y == ci)[:n_audio]):
            sf.write(out / "audio" / f"{cn.lower()}_{j:02d}.wav", x[i], sr, subtype="FLOAT")
    pick = np.concatenate([np.flatnonzero(y == ci)[:2] for ci in range(len(cl))])
    save_tensor_grid(tens[pick], y[pick], cl, out / "synthetic_spectrograms.png",
                     f"Synthetic log-spectrograms ({tag} G, step {step}; 0-8 kHz)")
    _mean_spectra_plot(ms, y, ref, to_db, out / "mean_spectra.png")
    print(json.dumps({"step": step, "gen": tag, **m["criteria_result"],
                      "cnn_balacc": m["cnn"]["synthetic"]["balanced_accuracy"],
                      "swap": m["label_swap"]["frac_pred_equals_intended"]}, indent=1))
    return m


def _mean_spectra_plot(ms, y, ref, to_db, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = np.arange(ms.shape[1]) * ref.sr / ref.sc.n_fft
    fig, axes = plt.subplots(1, len(ref.classes), figsize=(16, 3.2), sharey=True)
    for ci, (ax, c) in enumerate(zip(axes, ref.classes)):
        for name, arr, yy in (("real train", ref.mspec["real_train"], ref.y["real_train"]),
                              ("real val", ref.mspec["real_val"], ref.y["real_val"]),
                              ("synthetic", ms, y)):
            ax.plot(f, arr[yy == ci].mean(0) * to_db, label=name, lw=0.9)
        ax.set_xscale("symlog", linthresh=100); ax.set_title(c); ax.set_xlabel("Hz")
    axes[0].set_ylabel("mean log-magnitude (dB, relative)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the conditional spectrogram GAN")
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--checkpoint", nargs="*", default=[])
    ap.add_argument("--criteria-only", action="store_true")
    ap.add_argument("--generators", nargs="+", default=["ema", "raw"])
    ap.add_argument("--n-ref", type=int, default=48)
    ap.add_argument("--n-syn", type=int, default=48)
    a = ap.parse_args()
    cfg = load_config(a.config, ["data.protocol=strict"])
    configure_cache_dirs(cfg)
    keep_system_awake(True)
    run_dir = project_path(cfg["train"]["out_dir"]) / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ref = Reference(cfg, a.n_ref)
    cpath = run_dir / "criteria.json"
    if a.criteria_only:
        if cpath.exists():
            raise FileExistsError(f"{cpath} exists; criteria are pre-registered and not rewritten")
        crit = build_criteria(ref) | {"log_norm_check_real": ref.log_norm_check,
                                      "n_reference_per_class": a.n_ref}
        write_json(cpath, crit)
        print(json.dumps(crit, indent=1)); return
    crit = json.loads(cpath.read_text(encoding="utf-8"))
    for ck in a.checkpoint:
        for gname in a.generators:
            evaluate_checkpoint(ref, crit, project_path(ck), run_dir, use_ema=(gname == "ema"),
                                n_syn=a.n_syn)


if __name__ == "__main__":
    main()
