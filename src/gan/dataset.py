"""Memory-efficient waveform Dataset / DataLoader for GAN training, with leakage guards.

* Each item is memory-mapped from its ``.npy`` file and copied into a (1, L) float32 tensor,
  so RAM use is O(batch), not O(dataset).
* ``assert_training_only`` refuses any row that is not a real *training* cycle of a patient
  outside the validation (and, for the strict protocol, test) patient sets.
* ``InfiniteBatchSampler`` draws class-balanced (or uniform) batches from a seeded numpy
  generator whose state is stored in checkpoints, so resumed runs continue the same stream.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class LeakageError(RuntimeError):
    """Raised when non-training data would enter GAN training."""


def assert_training_only(df: pd.DataFrame, val_patients: set[str] | None = None,
                         test_patients: set[str] | None = None) -> None:
    if df.empty:
        raise LeakageError("Empty training frame")
    if set(df["split"].astype(str)) != {"train"}:
        raise LeakageError(f"Non-training rows present: {sorted(set(df['split']) - {'train'})}")
    if "synthetic" in df.columns and df["synthetic"].fillna(False).astype(bool).any():
        raise LeakageError("Synthetic rows must not be used to train the GAN")
    if df["npy_path"].astype(str).str.contains(r"(?:^|/)(?:test|val)[^/]*/", regex=True).any():
        raise LeakageError("npy_path points into a test/validation folder")
    pids = set(df["patient_id"].astype(str))
    if val_patients and (bad := pids & {str(p) for p in val_patients}):
        raise LeakageError(f"{len(bad)} validation patient(s) in GAN training data")
    if test_patients and (bad := pids & {str(p) for p in test_patients}):
        raise LeakageError(f"{len(bad)} test patient(s) in GAN training data")


class WaveformDataset(Dataset):
    """(waveform[1, L] float32, label_id int64) pairs read lazily from ``.npy`` files."""

    def __init__(self, df: pd.DataFrame, root: str | Path, classes: list[str], sample_len: int):
        self.root = Path(root)
        self.paths = df["npy_path"].astype(str).tolist()
        name_to_id = {c: i for i, c in enumerate(classes)}
        unknown = set(df["label_name"]) - set(name_to_id)
        if unknown:
            raise ValueError(f"Unknown labels: {unknown}")
        self.labels = np.array([name_to_id[n] for n in df["label_name"]], dtype=np.int64)
        if "label_id" in df.columns and not np.array_equal(self.labels, df["label_id"].to_numpy()):
            raise ValueError("label_name / label_id disagree with the configured class order")
        self.sample_len = sample_len

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        x = np.load(self.root / self.paths[i], mmap_mode="r")
        if x.shape != (self.sample_len,):
            raise ValueError(f"Unexpected shape {x.shape} for item {i}")
        x = torch.from_numpy(np.array(x, dtype=np.float32, copy=True)).unsqueeze(0)
        return x, torch.tensor(self.labels[i])


class InfiniteBatchSampler(Sampler[list[int]]):
    """Endless stream of index batches; class-balanced if ``balanced``.

    Balanced mode draws each element's class uniformly, then a random cycle of that class, so
    minority classes are seen as often as the majority. State is a numpy bit-generator state.
    """

    def __init__(self, labels: np.ndarray, batch_size: int, n_classes: int,
                 balanced: bool = True, seed: int = 0):
        self.labels = np.asarray(labels)
        self.batch_size = batch_size
        self.balanced = balanced
        self.by_class = [np.flatnonzero(self.labels == c) for c in range(n_classes)]
        self.present = [c for c in range(n_classes) if len(self.by_class[c])]
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[list[int]]:
        while True:
            yield self.next_batch()

    def __len__(self) -> int:  # nominal "epoch" length, used only for logging
        return max(1, len(self.labels) // self.batch_size)

    def next_batch(self) -> list[int]:
        if not self.balanced:
            return self.rng.integers(0, len(self.labels), self.batch_size).tolist()
        cls = self.rng.choice(self.present, self.batch_size)
        return [int(self.rng.choice(self.by_class[c])) for c in cls]

    def state_dict(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]


def make_loader(df: pd.DataFrame, root: str | Path, classes: list[str], sample_len: int,
                batch_size: int, balanced: bool, seed: int, num_workers: int = 0,
                pin_memory: bool = True) -> tuple[DataLoader, InfiniteBatchSampler]:
    """Build an infinite DataLoader. Use num_workers=0 for exactly reproducible resume."""
    ds = WaveformDataset(df, root, classes, sample_len)
    sampler = InfiniteBatchSampler(ds.labels, batch_size, len(classes), balanced, seed)
    # Dedicated generator: creating the iterator must not consume the global torch RNG,
    # otherwise a resumed run would diverge from an uninterrupted one.
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=num_workers,
                        pin_memory=pin_memory and torch.cuda.is_available(),
                        persistent_workers=num_workers > 0,
                        generator=torch.Generator().manual_seed(seed))
    return loader, sampler
