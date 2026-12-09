"""Conditional WaveGAN-style generator and projection critic for raw 16 kHz waveforms.

Generator  z ~ N(0, I) (latent_dim) ++ class embedding -> Linear -> (C0, init_len)
           -> n x [nearest Upsample(xS) -> Conv1d(k) -> LeakyReLU] -> Conv1d(k) -> tanh
           With init_len=125, S=4 and 5 stages: 125 -> 500 -> 2k -> 8k -> 32k -> 128000.
           Nearest-neighbour upsampling + convolution avoids transposed-conv checkerboard
           artefacts (Donahue et al., 2019, WaveGAN; Odena et al., 2016).
Critic     n x [Conv1d(k, stride S) -> LeakyReLU(0.2) -> PhaseShuffle(n)] -> flatten (phi)
           D(x, y) = w^T phi + <embed(y), phi>   (projection discriminator, Miyato & Koyama 2018)
           No batch normalisation (incompatible with the WGAN-GP per-sample gradient penalty).

Channel widths, kernel size, stride, phase shuffle and the initial length are all configurable.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhaseShuffle(nn.Module):
    """Randomly shift each example in time by an integer in [-n, n] with reflection padding.

    Prevents the critic from relying on the exact sample phase of periodic upsampling artefacts.
    """

    def __init__(self, n: int):
        super().__init__()
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n == 0 or not self.training:
            return x
        b, _, length = x.shape
        shifts = torch.randint(-self.n, self.n + 1, (b,), device=x.device)
        x = F.pad(x, (self.n, self.n), mode="reflect")
        base = torch.arange(length, device=x.device)
        idx = (base.unsqueeze(0) + self.n - shifts.unsqueeze(1))          # (b, L)
        return x.gather(2, idx.unsqueeze(1).expand(-1, x.size(1), -1))


class ConditionalGenerator(nn.Module):
    def __init__(self, n_classes: int, latent_dim: int = 100, embed_dim: int = 16,
                 channels: tuple[int, ...] = (256, 128, 64, 32, 16), kernel_size: int = 25,
                 init_len: int = 125, upsample: int = 4, sample_len: int = 128000):
        super().__init__()
        if init_len * upsample ** len(channels) != sample_len:
            raise ValueError(f"init_len * upsample**{len(channels)} = "
                             f"{init_len * upsample ** len(channels)} != sample_len {sample_len}")
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to preserve length")
        self.latent_dim, self.n_classes = latent_dim, n_classes
        self.init_len, self.c0 = init_len, channels[0]
        self.embed = nn.Embedding(n_classes, embed_dim)
        self.fc = nn.Linear(latent_dim + embed_dim, channels[0] * init_len)
        blocks = []
        outs = list(channels[1:]) + [channels[-1]]
        for c_in, c_out in zip(channels, outs):
            blocks += [nn.Upsample(scale_factor=upsample, mode="nearest"),
                       nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                       nn.LeakyReLU(0.2)]
        self.body = nn.Sequential(*blocks)
        self.out = nn.Conv1d(channels[-1], 1, kernel_size, padding=kernel_size // 2)

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.fc(torch.cat([z, self.embed(y)], dim=1))
        h = F.leaky_relu(h.view(-1, self.c0, self.init_len), 0.2)
        return torch.tanh(self.out(self.body(h)))                          # (B, 1, L)

    def sample_latent(self, n: int, device=None, generator: torch.Generator | None = None):
        return torch.randn(n, self.latent_dim, device=device, generator=generator)


class ConditionalCritic(nn.Module):
    def __init__(self, n_classes: int, channels: tuple[int, ...] = (16, 32, 64, 128, 256),
                 kernel_size: int = 25, stride: int = 4, phase_shuffle: int = 2,
                 sample_len: int = 128000):
        super().__init__()
        layers, c_in, length = [], 1, sample_len
        pad = (kernel_size - stride + 1) // 2         # k=25,s=4 -> 11: length / stride exactly
        for i, c_out in enumerate(channels):
            layers += [nn.Conv1d(c_in, c_out, kernel_size, stride=stride, padding=pad),
                       nn.LeakyReLU(0.2)]
            if phase_shuffle and i < len(channels) - 1:
                layers.append(PhaseShuffle(phase_shuffle))
            c_in = c_out
            length = math.floor((length + 2 * pad - kernel_size) / stride) + 1
        self.body = nn.Sequential(*layers)
        self.feat_dim = c_in * length
        self.fc = nn.Linear(self.feat_dim, 1)
        self.proj = nn.Embedding(n_classes, self.feat_dim)
        nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(self.feat_dim))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        phi = self.body(x).flatten(1)
        return self.fc(phi).squeeze(1) + (self.proj(y) * phi).sum(1)       # (B,)


def build_models(cfg: dict) -> tuple[ConditionalGenerator, ConditionalCritic]:
    m, d = cfg["model"], cfg["data"]
    n_classes, sample_len = len(d["classes"]), int(d["sample_len"])
    g = ConditionalGenerator(n_classes, m["latent_dim"], m["embed_dim"], tuple(m["g_channels"]),
                             m["kernel_size"], m["init_len"], m["upsample"], sample_len)
    c = ConditionalCritic(n_classes, tuple(m["d_channels"]), m["kernel_size"], m["upsample"],
                          m["phase_shuffle"], sample_len)
    return g, c


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
