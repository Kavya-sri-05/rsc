"""Lightweight log-Mel CNN used ONLY as a diagnostic for evaluating the conditional GAN.

This is not the project's respiratory-sound classifier (Modules 2-5); it is a small, fixed
probe that tells us whether generated waveforms carry class-specific evidence that a real-data
classifier recognises, and supplies an embedding for diversity / Frechet / nearest-neighbour
diagnostics.

* Trained on real GAN-train cycles only (the split the GAN itself is trained on).
* Evaluated on the real patient-wise validation partition. The official test set is never used.
* Fixed recipe chosen in advance (no tuning on validation, no data augmentation): 30 epochs,
  Adam 1e-3, weight decay 1e-4, class-weighted cross-entropy, final-epoch weights are kept.

    python -m src.gan.diag_cnn --protocol strict
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .train import configure_cache_dirs
from .utils import load_gan_config, project_path, seed_everything, write_json

N_FFT, HOP, N_MELS, FMIN = 1024, 256, 64, 50.0


def _torch():
    import torch
    return torch


def build_logmel(sr: int):
    import librosa
    import torch
    import torch.nn as nn

    class LogMel(nn.Module):
        """Waveform (B, L) -> log-Mel (B, 1, N_MELS, T) computed on the model's device."""

        def __init__(self):
            super().__init__()
            fb = librosa.filters.mel(sr=sr, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=sr / 2)
            self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))
            self.register_buffer("window", torch.hann_window(N_FFT))

        def forward(self, x):
            spec = torch.stft(x, N_FFT, HOP, window=self.window, return_complex=True).abs() ** 2
            return torch.log(self.fb @ spec + 1e-6).unsqueeze(1)

    return LogMel()


def build_cnn(n_classes: int, emb_dim: int = 64):
    import torch.nn as nn

    class DiagCNN(nn.Module):
        def __init__(self):
            super().__init__()
            chans, layers, c_in = (16, 32, 64, 128), [], 1
            for c in chans:
                layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                           nn.ReLU(inplace=True), nn.MaxPool2d(2)]
                c_in = c
            self.features = nn.Sequential(*layers)
            self.emb = nn.Sequential(nn.Linear(c_in, emb_dim), nn.ReLU(inplace=True))
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(emb_dim, n_classes)
            self.register_buffer("mel_mean", None)
            self.register_buffer("mel_std", None)

        def embed(self, mel):
            m = (mel - self.mel_mean) / self.mel_std
            return self.emb(self.features(m).mean(dim=(2, 3)))

        def forward(self, mel):
            return self.head(self.drop(self.embed(mel)))

    return DiagCNN()


class DiagnosticClassifier:
    """Wraps LogMel + DiagCNN for waveform input (numpy or torch, shape (N, L))."""

    def __init__(self, model, logmel, classes, device):
        self.model, self.logmel, self.classes, self.device = model.eval(), logmel, classes, device

    def _batches(self, waves, bs=32):
        torch = _torch()
        for i in range(0, len(waves), bs):
            x = torch.as_tensor(np.asarray(waves[i:i + bs], dtype=np.float32), device=self.device)
            yield self.logmel(x)

    def predict_proba(self, waves) -> np.ndarray:
        torch = _torch()
        with torch.no_grad():
            return np.concatenate([torch.softmax(self.model(m), 1).cpu().numpy()
                                   for m in self._batches(waves)])

    def embed(self, waves) -> np.ndarray:
        torch = _torch()
        with torch.no_grad():
            return np.concatenate([self.model.embed(m).cpu().numpy() for m in self._batches(waves)])


def classification_metrics(y_true, y_pred, classes) -> dict:
    from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                                 recall_score)
    labels = list(range(len(classes)))
    return {
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                         zero_division=0)), 4),
        "per_class_recall": {c: round(float(r), 4) for c, r in zip(
            classes, recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0))},
        "confusion(rows=true)": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n": int(len(y_true)),
    }


def diag_dir(cfg: dict, protocol: str) -> Path:
    return project_path(cfg["train"]["out_dir"]) / "diag_cnn" / f"{protocol}_seed{cfg['seed']}"


def train_diag_cnn(cfg: dict, protocol: str | None = None, epochs: int = 30, batch: int = 32,
                   lr: float = 1e-3, wd: float = 1e-4) -> dict:
    configure_cache_dirs(cfg)
    torch = _torch()
    import torch.nn.functional as F

    from .splits import load_split

    protocol = protocol or cfg["data"]["protocol"]
    classes, sr = list(cfg["data"]["classes"]), int(cfg["data"]["sr"])
    seed = int(cfg["seed"])
    seed_everything(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, summary = load_split(cfg, protocol)
    root = project_path(cfg["data"]["processed_root"])
    logmel = build_logmel(sr).to(dev)

    def mels(df):
        out = []
        for i in range(0, len(df), 64):
            x = np.stack([np.load(root / p) for p in df["npy_path"].iloc[i:i + 64]])
            with torch.no_grad():
                out.append(logmel(torch.as_tensor(x, device=dev)).cpu())
        return torch.cat(out)

    t0 = time.time()
    m_tr, m_va = mels(tr), mels(va)
    cid = {c: i for i, c in enumerate(classes)}
    y_tr = torch.tensor(tr["label_name"].map(cid).to_numpy())
    y_va = va["label_name"].map(cid).to_numpy()

    model = build_cnn(len(classes))
    model.mel_mean = m_tr.mean(dim=(0, 3), keepdim=True)[0:1]            # (1, 1, M, 1)
    model.mel_std = m_tr.std(dim=(0, 3), keepdim=True)[0:1] + 1e-5
    model = model.to(dev)
    counts = torch.bincount(y_tr, minlength=len(classes)).float()
    weight = (counts.sum() / (len(classes) * counts)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    gen = torch.Generator().manual_seed(seed)
    history = []
    clf = DiagnosticClassifier(model, logmel, classes, dev)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(y_tr), generator=gen)
        tot = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(m_tr[idx].to(dev)), y_tr[idx].to(dev), weight=weight)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = np.concatenate([model(m_va[i:i + 64].to(dev)).argmax(1).cpu().numpy()
                                 for i in range(0, len(m_va), 64)])
        vm = classification_metrics(y_va, pv, classes)
        history.append({"epoch": ep, "train_loss": round(tot / len(perm), 4),
                        "val_balanced_accuracy": vm["balanced_accuracy"], "val_macro_f1": vm["macro_f1"]})
        print(history[-1])

    model.eval()
    with torch.no_grad():
        ptr = np.concatenate([model(m_tr[i:i + 64].to(dev)).argmax(1).cpu().numpy()
                              for i in range(0, len(m_tr), 64)])
    metrics = {
        "purpose": "diagnostic probe for GAN evaluation only (not the project classifier)",
        "protocol": protocol, "seed": seed, "epochs": epochs, "selection": "final epoch (fixed)",
        "source_manifest_sha256": summary["source_manifest_sha256"],
        "train_real": classification_metrics(y_tr.numpy(), ptr, classes),
        "val_real": classification_metrics(y_va, pv, classes),
        "chance_balanced_accuracy": round(1 / len(classes), 4),
        "train_seconds": round(time.time() - t0, 1),
    }
    out = diag_dir(cfg, protocol)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "sr": sr,
                "source_manifest_sha256": summary["source_manifest_sha256"], "protocol": protocol},
               out / "diag_cnn.pt")
    write_json(out / "metrics.json", metrics)
    with open(out / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=1)
    return metrics


def load_diag_classifier(cfg: dict, protocol: str, device=None) -> DiagnosticClassifier:
    torch = _torch()
    path = diag_dir(cfg, protocol) / "diag_cnn.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_cnn(len(ck["classes"]))
    model.mel_mean = ck["state_dict"]["mel_mean"]
    model.mel_std = ck["state_dict"]["mel_std"]
    model.load_state_dict(ck["state_dict"])
    return DiagnosticClassifier(model.to(dev), build_logmel(ck["sr"]).to(dev), ck["classes"], dev)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the diagnostic log-Mel CNN (GAN evaluation only)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--protocol", choices=["strict", "official"], default=None)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    cfg = load_gan_config(args.config)
    m = train_diag_cnn(cfg, args.protocol, args.epochs)
    print(json.dumps({k: m[k] for k in ("train_real", "val_real", "train_seconds")}, indent=1))


if __name__ == "__main__":
    main()
