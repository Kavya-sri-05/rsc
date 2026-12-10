"""Spectrogram -> waveform reconstruction feasibility (no GAN, no training).

    python -m src.specgan.recon_feasibility [--per-class 16] [--n-iter 100]

1. Data check over every strict GAN-train and validation array, against Member 1's format
   (aggregate only): shape, dtype, finiteness, peak normalisation, class counts, patient overlap.
2. For a seeded, class-stratified set of REAL cycles from the strict GAN-train split and the
   held-out validation split (both inside the official ICBHI training partition; no test data),
   and for each candidate STFT configuration:
     * transform-only check: log-magnitude round trip with the TRUE phase (floor loss only)
     * Griffin-Lim reconstruction from the log-magnitude alone
   It compares spectra, envelopes, crackle and wheeze proxies, log-mel features and, on
   validation clips only, the frozen diagnostic CNN's predictions.
3. Writes a few original/reconstructed WAVs and a figure locally (runs/ is gitignored).

Output: runs/specgan/recon_feasibility/ (never overwritten). Example files carry anonymous
names (class + index), not recording names.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from ..gan.evaluate import ENV_HOP, envelope, logmel, tonal_excess_db
from ..gan.train import configure_cache_dirs
from ..gan.utils import load_gan_config, project_path, seed_everything, write_json

CONFIGS = {"nfft256_hop64": (256, 64), "nfft512_hop128": (512, 128), "nfft1024_hop256": (1024, 256)}


# ----------------------------------------------------------------------------- descriptors
def _band(x: np.ndarray, sr: int, lo: float = 150.0, hi: float = 2000.0) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=sr, output="sos"), x)


def crackle_proxies(x: np.ndarray, sr: int) -> dict:
    """Transient content in 150-2000 Hz: excess kurtosis and rate of short, isolated peaks
    above 8 robust SDs (min spacing 10 ms). Smearing of transients lowers both."""
    from scipy.signal import find_peaks
    from scipy.stats import kurtosis
    b = _band(x, sr)
    a = np.abs(b)
    thr = 8 * 1.4826 * np.median(a) + 1e-12
    peaks, _ = find_peaks(a, height=thr, distance=int(0.010 * sr))
    return {"band_kurtosis": float(kurtosis(b)), "transient_rate_hz": len(peaks) / (len(x) / sr)}


def wheeze_tonality_db(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256) -> float:
    """Local tonality in 100-2000 Hz: per frame, the highest log-power peak above a 31-bin
    median spectral floor; mean over the 10% most tonal frames (wheezes are >= 100 ms tones)."""
    import librosa
    from scipy.ndimage import median_filter
    p = 10 * np.log10(np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop)) ** 2 + 1e-12)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    excess = (p - median_filter(p, size=(31, 1), mode="nearest"))[(f >= 100) & (f <= 2000)]
    per_frame = excess.max(0)
    return float(np.sort(per_frame)[-max(1, len(per_frame) // 10):].mean())


def centroid_hz(x: np.ndarray, sr: int) -> float:
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float((p * f).sum() / (p.sum() + 1e-12))


def describe(x: np.ndarray, sr: int) -> dict:
    return {"centroid_hz": centroid_hz(x, sr), "tonal_excess_db": tonal_excess_db(x),
            "wheeze_tonality_db": wheeze_tonality_db(x, sr), **crackle_proxies(x, sr)}


def pair_metrics(x: np.ndarray, y: np.ndarray, sr: int, spec_x: np.ndarray, spec_y: np.ndarray) -> dict:
    """x original, y reconstruction; spec_* = |STFT| in the configuration under test."""
    sc = float(np.linalg.norm(spec_x - spec_y) / (np.linalg.norm(spec_x) + 1e-12))
    lx, ly = (20 * np.log10(np.maximum(s, 1e-5)) for s in (spec_x, spec_y))
    lsd = float(np.sqrt(((lx - ly) ** 2).mean(0)).mean())
    ex, ey = envelope(x), envelope(y)
    mx, my = logmel(x, sr), logmel(y, sr)
    return {"spectral_convergence": sc, "log_spectral_distance_db": lsd,
            "envelope_corr": float(np.corrcoef(ex, ey)[0, 1]),
            "logmel_mae_db": float(np.abs(mx - my).mean()),
            "waveform_snr_db": float(10 * np.log10((x ** 2).sum() / (((x - y) ** 2).sum() + 1e-12)))}


# ----------------------------------------------------------------------------- data check
def data_check(cfg: dict, gan_train, val) -> dict:
    from ..config import load_config as load_preprocess_config
    from ..gan.splits import official_partition_patients
    d = cfg["data"]
    root, L = project_path(d["processed_root"]), int(d["sample_len"])
    pcfg = load_preprocess_config(project_path(d["preprocess_config"]))
    test_p = official_partition_patients(project_path(pcfg["paths"]["icbhi_dir"]),
                                         pcfg["icbhi"]["split_file_name"])["test"]
    out = {"preprocess_audio_config": pcfg["audio"]}
    for name, df in (("gan_train", gan_train), ("val", val)):
        bad_shape = bad_dtype = nonfinite = 0
        peaks, rms, hf = [], [], []
        for i, p in enumerate(df["npy_path"]):
            x = np.load(root / p, mmap_mode="r")
            bad_shape += x.shape != (L,)
            bad_dtype += x.dtype != np.float32
            xa = np.asarray(x, dtype=np.float64)
            nonfinite += not np.isfinite(xa).all()
            peaks.append(np.abs(xa).max()); rms.append(np.sqrt((xa ** 2).mean()))
            if i % 10 == 0:                       # energy above 4 kHz on a 10% subsample
                P = np.abs(np.fft.rfft(xa)) ** 2
                hf.append(P[len(P) // 2:].sum() / (P.sum() + 1e-12))
        peaks = np.array(peaks)
        pid = set(df["patient_id"].astype(str))
        out[name] = {"n_cycles": int(len(df)), "n_patients": len(pid),
                     "class_counts": df["label_name"].value_counts().to_dict(),
                     "bad_shape": int(bad_shape), "bad_dtype": int(bad_dtype),
                     "non_finite": int(nonfinite),
                     "peak_abs": {"min": float(peaks.min()), "max": float(peaks.max()),
                                  "frac_within_1e-3_of_1": float((np.abs(peaks - 1) < 1e-3).mean())},
                     "rms_median": float(np.median(rms)),
                     "padded_frac": float(df["padded"].astype(str).str.lower().eq("true").mean()),
                     "truncated_frac": float(df["truncated"].astype(str).str.lower().eq("true").mean()),
                     "energy_frac_above_4khz_median": float(np.median(hf)),
                     "energy_frac_above_4khz_p90": float(np.quantile(hf, 0.9)),
                     "patients_also_in_official_test": len(pid & {str(p) for p in test_p})}
    out["patient_overlap_gan_train_val"] = len(set(gan_train["patient_id"].astype(str))
                                               & set(val["patient_id"].astype(str)))
    out["device_counts"] = {n: df["device"].value_counts().to_dict()
                            for n, df in (("gan_train", gan_train), ("val", val))}
    return out


# ----------------------------------------------------------------------------- main
def run(cfg: dict, per_class: int = 16, n_iter: int = 100, n_examples: int = 2) -> dict:
    configure_cache_dirs(cfg)
    import torch
    from ..gan.diag_cnn import classification_metrics, load_diag_classifier
    from ..gan.splits import load_split
    from .spectral import SpecConfig, griffin_lim, istft, peak_normalise, stft, to_logspec, from_logspec

    out_dir = project_path(cfg["train"]["out_dir"]).parent / "specgan" / "recon_feasibility"
    if (out_dir / "results.json").exists():
        raise FileExistsError(f"{out_dir} already has results; refusing to overwrite")
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    seed_everything(int(cfg["seed"]))
    t0 = time.time()

    d = cfg["data"]
    classes, sr, L = list(d["classes"]), int(d["sr"]), int(d["sample_len"])
    root = project_path(d["processed_root"])
    gan_train, val, summary = load_split(cfg)
    assert summary["protocol"] == "strict"
    res = {"data_check": data_check(cfg, gan_train, val)}
    print(json.dumps(res["data_check"], indent=1, default=str))

    rng = np.random.default_rng(int(cfg["seed"]))
    sets = {}
    for name, df in (("gan_train", gan_train), ("val", val)):
        idx = []
        for c in classes:
            pos = np.flatnonzero(df["label_name"].to_numpy() == c)
            idx.extend(rng.permutation(pos)[:per_class].tolist())
        sub = df.iloc[sorted(idx)]
        x = np.stack([np.load(root / p).astype(np.float32) for p in sub["npy_path"]])
        y = np.array([classes.index(c) for c in sub["label_name"]])
        sets[name] = (x, y)
    res["n_clips"] = {k: {c: int((v[1] == i).sum()) for i, c in enumerate(classes)}
                      for k, v in sets.items()}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = load_diag_classifier(cfg, "strict")
    res["gl"] = {"n_iter": n_iter, "momentum": 0.99, "init": "random phase, seed 0"}
    res["configs"], recon_keep = {}, {}
    orig_desc = {k: [describe(xx, sr) for xx in v[0]] for k, v in sets.items()}

    for cname, (n_fft, hop) in CONFIGS.items():
        sc = SpecConfig(n_fft=n_fft, hop=hop, sr=sr, length=L)
        cres = {"stft": sc.describe()}
        for sname, (x, y) in sets.items():
            xt = torch.from_numpy(x).to(dev)
            recs, oracle, secs = [], [], 0.0
            for i in range(0, len(xt), 16):
                X = stft(xt[i:i + 16], sc)
                mag = from_logspec(to_logspec(X.abs(), sc), sc)      # transform round trip
                oracle.append(istft(mag * torch.polar(torch.ones_like(mag), X.angle()), sc).cpu())
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.time()
                recs.append(peak_normalise(griffin_lim(mag, sc, n_iter)).float())
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                secs += time.time() - t1
            rec = torch.cat(recs)
            spec_o = stft(xt, sc).abs().cpu().numpy()
            spec_r = stft(rec, sc).abs().cpu().numpy()
            rec = rec.cpu().numpy(); oracle = torch.cat(oracle).numpy()
            fmt = {"length_ok": bool(rec.shape[1] == L), "dtype": str(rec.dtype),
                   "mono_2d_batch": rec.ndim == 2, "all_finite": bool(np.isfinite(rec).all()),
                   "peak_abs_max_dev_from_1": float(np.abs(np.abs(rec).max(1) - 1).max())}
            per = [pair_metrics(x[i], rec[i], sr, spec_o[i], spec_r[i]) for i in range(len(x))]
            orc = [float(10 * np.log10((x[i] ** 2).sum() / (((x[i] - oracle[i]) ** 2).sum() + 1e-20)))
                   for i in range(len(x))]
            rdesc = [describe(rr, sr) for rr in rec]
            by_class = {}
            for ci, c in enumerate(classes):
                m = y == ci
                if not m.any():
                    continue
                agg = {k: round(float(np.median([p[k] for p, mm in zip(per, m) if mm])), 4)
                       for k in per[0]}
                for k in rdesc[0]:
                    o = np.array([dd[k] for dd, mm in zip(orig_desc[sname], m) if mm])
                    r = np.array([dd[k] for dd, mm in zip(rdesc, m) if mm])
                    agg[f"{k}_orig_median"] = round(float(np.median(o)), 3)
                    agg[f"{k}_recon_median"] = round(float(np.median(r)), 3)
                    agg[f"{k}_corr"] = round(float(np.corrcoef(o, r)[0, 1]), 3) if len(o) > 2 else None
                by_class[c] = agg
            sres = {"format": fmt, "oracle_phase_snr_db_min": round(float(np.min(orc)), 2),
                    "oracle_phase_snr_db_median": round(float(np.median(orc)), 2),
                    "gl_seconds_per_clip": round(secs / len(x), 4),
                    "overall_median": {k: round(float(np.median([p[k] for p in per])), 4) for k in per[0]},
                    "by_class": by_class}
            if sname == "val":                    # CNN was trained on gan_train: use val only
                po, pr = cnn.predict_proba(x), cnn.predict_proba(rec)
                sres["diag_cnn"] = {
                    "original": classification_metrics(y, po.argmax(1), classes),
                    "reconstructed": classification_metrics(y, pr.argmax(1), classes),
                    "prediction_agreement": round(float((po.argmax(1) == pr.argmax(1)).mean()), 4),
                    "mean_abs_prob_diff": round(float(np.abs(po - pr).sum(1).mean() / 2), 4)}
            cres[sname] = sres
            if sname == "gan_train":
                recon_keep[cname] = rec
        res["configs"][cname] = cres
        print(cname, json.dumps({s: cres[s]["overall_median"] for s in sets}, indent=0))

    # ------------------------------------------------------------ examples + figure (local)
    import soundfile as sf
    x, y = sets["gan_train"]
    ex_files = []
    for ci, c in enumerate(classes):
        for k, i in enumerate(np.flatnonzero(y == ci)[:n_examples]):
            base = out_dir / "audio" / f"{c.lower()}_{k}"
            sf.write(f"{base}_original.wav", x[i], sr, subtype="FLOAT")
            for cname, rec in recon_keep.items():
                sf.write(f"{base}_recon_{cname}.wav", rec[i], sr, subtype="FLOAT")
            ex_files.append(base.name)
    res["examples"] = {"dir": (out_dir / "audio").as_posix(), "stems": ex_files,
                       "note": "local only (gitignored); FLOAT WAV, 16 kHz, peak-normalised"}
    _figure(out_dir / "orig_vs_recon.png", x, y, recon_keep["nfft512_hop128"], classes, sr)
    res["runtime_seconds"] = round(time.time() - t0, 1)
    write_json(out_dir / "results.json", res)
    print("written:", (out_dir / "results.json").as_posix())
    return res


def _figure(path, x, y, rec, classes, sr) -> None:
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(classes), 3, figsize=(15, 3.2 * len(classes)))
    for r, c in enumerate(classes):
        i = int(np.flatnonzero(y == r)[0])
        for col, (sig, title) in enumerate(((x[i], "original"), (rec[i], "Griffin-Lim, n_fft 512 / hop 128"))):
            S = 20 * np.log10(np.abs(librosa.stft(sig, n_fft=512, hop_length=128)) + 1e-5)
            ax[r, col].imshow(S[:129], origin="lower", aspect="auto", vmin=-60, vmax=S.max(),
                              extent=[0, len(sig) / sr, 0, 4000], cmap="magma")
            ax[r, col].set_title(f"{c}: {title} (0-4 kHz)")
        t = np.arange(len(envelope(x[i]))) * ENV_HOP / sr
        ax[r, 2].plot(t, envelope(x[i]), label="original", lw=0.8)
        ax[r, 2].plot(t, envelope(rec[i]), label="reconstructed", lw=0.8, alpha=0.8)
        ax[r, 2].set_title(f"{c}: 16 ms RMS envelope"); ax[r, 2].legend()
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--per-class", type=int, default=16)
    ap.add_argument("--n-iter", type=int, default=100)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    run(load_gan_config(a.config, ["data.protocol=strict", *a.set]), a.per_class, a.n_iter)


if __name__ == "__main__":
    main()
