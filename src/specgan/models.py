"""Lightweight conditional 2D GAN on 1 x 256 x 1000 log-magnitude spectrograms.

Generator (SNGAN/BigGAN-style, reduced for a 4 GB GPU):
    z (128) -> Linear -> (C0, 4, T0) with T0 = ceil(T / 64)
    6 residual up-blocks: [CBN -> ReLU -> nearest x2 -> conv3x3 -> CBN -> ReLU -> conv3x3]
                          + (nearest x2 -> conv1x1) shortcut
    BN -> ReLU -> conv3x3 -> tanh  -> (1, 256, 64*T0), cropped to (1, F, T)
    Class conditioning at every stage: conditional BatchNorm whose gain and bias are linear
    functions of a learned class embedding (de Vries et al., 2017; Miyato & Koyama, 2018).
Discriminator:
    6 residual down-blocks with spectral normalisation (Miyato et al., 2018), avg-pool x2,
    global sum pooling -> phi; output = Linear(phi) + <embed(y), phi>  (projection, Miyato &
    Koyama, 2018). No batch normalisation. Works for any input size.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm as SN


class CondBatchNorm2d(nn.Module):
    def __init__(self, c: int, embed_dim: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(c, affine=False)
        self.gain, self.bias = nn.Linear(embed_dim, c), nn.Linear(embed_dim, c)
        nn.init.zeros_(self.gain.weight); nn.init.ones_(self.gain.bias)
        nn.init.zeros_(self.bias.weight); nn.init.zeros_(self.bias.bias)

    def forward(self, x, e):
        return self.bn(x) * self.gain(e)[:, :, None, None] + self.bias(e)[:, :, None, None]


class GBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, embed_dim: int):
        super().__init__()
        self.bn1, self.bn2 = CondBatchNorm2d(c_in, embed_dim), CondBatchNorm2d(c_out, embed_dim)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.sc = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x, e):
        h = F.interpolate(F.relu(self.bn1(x, e)), scale_factor=2, mode="nearest")
        h = self.c2(F.relu(self.bn2(self.c1(h), e)))
        return h + self.sc(F.interpolate(x, scale_factor=2, mode="nearest"))


class SpecGenerator(nn.Module):
    def __init__(self, n_classes: int, out_shape: tuple[int, int] = (256, 1000),
                 latent_dim: int = 128, embed_dim: int = 128,
                 channels: tuple[int, ...] = (256, 256, 128, 64, 32, 16)):
        super().__init__()
        self.latent_dim, self.out_shape = latent_dim, tuple(out_shape)
        n_up = len(channels)
        self.f0 = out_shape[0] // 2 ** n_up
        self.t0 = math.ceil(out_shape[1] / 2 ** n_up)
        if self.f0 * 2 ** n_up != out_shape[0] or self.f0 < 1:
            raise ValueError("frequency size must be a multiple of 2**len(g_channels)")
        self.embed = nn.Embedding(n_classes, embed_dim)
        self.fc = nn.Linear(latent_dim, channels[0] * self.f0 * self.t0)
        outs = list(channels[1:]) + [channels[-1]]
        self.blocks = nn.ModuleList(GBlock(ci, co, embed_dim) for ci, co in zip(channels, outs))
        self.bn_out = nn.BatchNorm2d(outs[-1])
        self.out = nn.Conv2d(outs[-1], 1, 3, padding=1)

    def sample_latent(self, n: int, device=None, generator: torch.Generator | None = None):
        if generator is not None:
            return torch.randn(n, self.latent_dim, generator=generator).to(device)
        return torch.randn(n, self.latent_dim, device=device)

    def forward(self, z, y):
        e = self.embed(y)
        h = self.fc(z).view(z.size(0), -1, self.f0, self.t0)
        for b in self.blocks:
            h = b(h, e)
        h = torch.tanh(self.out(F.relu(self.bn_out(h))))
        return h[:, :, : self.out_shape[0], : self.out_shape[1]]          # (B, 1, F, T)


class DBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, first: bool = False):
        super().__init__()
        self.first = first
        self.c1 = SN(nn.Conv2d(c_in, c_out, 3, padding=1))
        self.c2 = SN(nn.Conv2d(c_out, c_out, 3, padding=1))
        self.sc = SN(nn.Conv2d(c_in, c_out, 1))

    def forward(self, x):
        h = x if self.first else F.relu(x)
        h = F.avg_pool2d(self.c2(F.relu(self.c1(h))), 2)
        return h + F.avg_pool2d(self.sc(x), 2)


class SpecDiscriminator(nn.Module):
    def __init__(self, n_classes: int, channels: tuple[int, ...] = (16, 32, 64, 128, 256, 256)):
        super().__init__()
        ins = [1] + list(channels[:-1])
        self.blocks = nn.Sequential(*[DBlock(ci, co, first=(i == 0))
                                      for i, (ci, co) in enumerate(zip(ins, channels))])
        self.fc = SN(nn.Linear(channels[-1], 1))
        self.embed = SN(nn.Embedding(n_classes, channels[-1]))

    def features(self, x):
        return F.relu(self.blocks(x)).sum(dim=(2, 3))                    # (B, C)

    def forward(self, x, y):
        phi = self.features(x)
        return self.fc(phi).squeeze(1) + (self.embed(y) * phi).sum(1)


def build_models(cfg: dict) -> tuple[SpecGenerator, SpecDiscriminator]:
    from .spectral import SpecConfig, gan_shape
    m, d = cfg["model"], cfg["data"]
    sc = spec_config(cfg)
    n = len(d["classes"])
    g = SpecGenerator(n, gan_shape(sc), int(m["latent_dim"]), int(m["embed_dim"]),
                      tuple(m["g_channels"]))
    return g, SpecDiscriminator(n, tuple(m["d_channels"]))


def spec_config(cfg: dict):
    from .spectral import SpecConfig
    s, d = cfg["spec"], cfg["data"]
    return SpecConfig(n_fft=int(s["n_fft"]), hop=int(s["hop"]), floor=float(s["floor"]),
                      sr=int(d["sr"]), length=int(d["sample_len"]))


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
