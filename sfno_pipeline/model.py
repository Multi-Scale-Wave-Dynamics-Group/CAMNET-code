"""Compact SFNO-style neural operator implemented directly in PyTorch."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """Low-mode spectral convolution using ``torch.fft``.

    This is a compact Fourier neural-operator layer. It preserves the SFNO
    training/inference flow without depending on CAMNET internals.
    """

    def __init__(self, in_channels: int, out_channels: int, modes_x: int, modes_y: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = modes_x
        self.modes_y = modes_y
        scale = 1.0 / math.sqrt(in_channels * out_channels)
        self.weight_real = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_x, modes_y))
        self.weight_imag = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes_x, modes_y))

    @property
    def weight(self) -> torch.Tensor:
        return torch.complex(self.weight_real, self.weight_imag)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(
            batch,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        mx = min(self.modes_x, height)
        my = min(self.modes_y, width // 2 + 1)
        out_ft[:, :, :mx, :my] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, :mx, :my],
            self.weight[:, :, :mx, :my],
        )
        return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")


class SpectralBlock(nn.Module):
    def __init__(self, width: int, modes_x: int, modes_y: int, dropout: float):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes_x, modes_y)
        self.local = nn.Conv2d(width, width, kernel_size=1)
        self.norm = nn.GroupNorm(1, width)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.spectral(x) + self.local(x)
        x = F.gelu(self.norm(x))
        x = self.dropout(x)
        return x + residual


class CompactSFNO(nn.Module):
    """Small SFNO-style model for physical field forecasting."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        width: int = 128,
        depth: int = 6,
        modes_x: int = 32,
        modes_y: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.encoder = nn.Conv2d(in_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [SpectralBlock(width, modes_x, modes_y, dropout) for _ in range(depth)]
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        for block in self.blocks:
            x = block(x)
        return self.decoder(x)


def build_model(cfg: dict, in_channels: int, out_channels: int) -> CompactSFNO:
    model_cfg = cfg["model"]
    return CompactSFNO(
        in_channels=in_channels,
        out_channels=out_channels,
        width=int(model_cfg.get("width", 128)),
        depth=int(model_cfg.get("depth", 6)),
        modes_x=int(model_cfg.get("modes_x", 32)),
        modes_y=int(model_cfg.get("modes_y", 32)),
        dropout=float(model_cfg.get("dropout", 0.0)),
    )
