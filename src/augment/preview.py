"""Listen to and look at each operation on one real clip (for checking and for reviews).

    python -m src.augment.preview --manifest data/merged/icbhi_real_only.csv --label Crackle

Writes original/noise/shift/stretch .wav files and preview.png to data/augmented_preview/<id>/.
"""
from __future__ import annotations

import argparse

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from ..config import load_config, resolve
from .generate import raw_sample_rates
from .waveform import OPS, WaveformAugmenter, sample_rng


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--label", default="Crackle", help="label_name to pick a clip from")
    ap.add_argument("--index", type=int, default=0, help="which clip of that label")
    ap.add_argument("--data-root", default="data/processed")
    a = ap.parse_args()
    df = pd.read_csv(resolve(a.manifest))
    sel = df[df["label_name"].eq(a.label)]
    if sel.empty:
        raise SystemExit(f"No label {a.label!r}; available: {sorted(df['label_name'].unique())}")
    row = sel.iloc[a.index].to_dict()
    cfg = load_config(resolve("configs/augment.yaml"))
    sr = cfg["sr"]
    x = np.load(resolve(row.get("data_root", a.data_root)) / row["npy_path"]).astype(np.float32)
    sr0 = raw_sample_rates(pd.DataFrame([row])).get(row.get("source_file"))
    clips = {"original": (x, f"recorded at {sr0} Hz" if sr0 else "")}
    for op in OPS:
        y, info = WaveformAugmenter(cfg, (op,))(x, row["orig_duration_sec"],
                                                sample_rng(cfg["seed"], row["sample_id"], 0),
                                                row["dataset"], sr0)
        value = {"noise": f"SNR {info['aug_snr_db']} dB, up to {info['aug_noise_max_hz']} Hz", "shift": f"{info['aug_shift_sec']} s",
                 "stretch": f"rate {info['aug_stretch_rate']}"}[op]
        clips[op] = (y, value)

    out = resolve("data/augmented_preview") / str(row["sample_id"])
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(len(clips), 2, figsize=(13, 9), constrained_layout=True)
    t = np.arange(len(x)) / sr
    for i, (name, (y, value)) in enumerate(clips.items()):
        sf.write(out / f"{name}.wav", y, sr)
        ax[i, 0].plot(t, y, lw=0.4)
        ax[i, 0].set(title=f"{name}  {value}", ylim=(-1.05, 1.05), xlim=(0, 8), ylabel="amplitude")
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64), ref=np.max)
        ax[i, 1].imshow(mel, origin="lower", aspect="auto", extent=(0, 8, 0, 64), cmap="magma",
                        vmin=-80, vmax=0)
        ax[i, 1].set(title=f"{name}: log-mel", ylabel="mel band")
    ax[-1, 0].set_xlabel("time (s)"); ax[-1, 1].set_xlabel("time (s)")
    fig.suptitle(f"{row['sample_id']}  |  {row['label_name']}  |  "
                 f"breath length {row['orig_duration_sec']} s")
    fig.savefig(out / "preview.png", dpi=110)
    print("written:", out)


if __name__ == "__main__":
    main()
