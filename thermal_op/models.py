"""Neural operators for the package thermal problem (PyTorch).

Both models map the (11, N, N) package input (power map + 10 broadcast
package scalars, see package.py) to the (1, N, N) normalized die temperature
rise. Two extra channels with the x / y cell-centre coordinates are appended
inside the model, so it knows where the die edges are.

* FNO2d  Fourier neural operator (Li et al. 2021). The die is not periodic, so
         the input is zero-padded before the FFT and cropped after.
* UNet   a plain convolutional U-Net baseline.

`build_model(name, **kw)` constructs either from a config dict, which is what
checkpoints store.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _coords(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    ys = (torch.arange(h, device=x.device, dtype=x.dtype) + 0.5) / h
    xs = (torch.arange(w, device=x.device, dtype=x.dtype) + 0.5) / w
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.cat([x, gx.expand(b, 1, h, w), gy.expand(b, 1, h, w)], dim=1)


class SpectralConv2d(nn.Module):
    """Multiply the lowest `modes` Fourier modes by learned complex weights."""

    def __init__(self, cin: int, cout: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (cin * cout)
        self.w1 = nn.Parameter(scale * torch.randn(cin, cout, modes, modes, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(cin, cout, modes, modes, dtype=torch.cfloat))

    def forward(self, x):
        b, _, h, w = x.shape
        m = self.modes
        xf = torch.fft.rfft2(x.float())
        out = torch.zeros(b, self.w1.shape[1], h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m, :m], self.w1)
        out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m:, :m], self.w2)
        return torch.fft.irfft2(out, s=(h, w)).to(x.dtype)


class FNO2d(nn.Module):
    def __init__(self, in_channels: int = 11, out_channels: int = 1, width: int = 48, modes: int = 16,
                 layers: int = 4, pad: int = 8):
        super().__init__()
        self.pad = pad
        self.lift = nn.Conv2d(in_channels + 2, width, 1)
        self.spec = nn.ModuleList(SpectralConv2d(width, width, modes) for _ in range(layers))
        self.skip = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, out_channels, 1))

    def forward(self, x):
        h = self.lift(_coords(x))
        if self.pad:
            h = F.pad(h, (0, self.pad, 0, self.pad))
        for i, (s, k) in enumerate(zip(self.spec, self.skip)):
            h = s(h) + k(h)
            if i < len(self.spec) - 1:
                h = F.gelu(h)
        if self.pad:
            h = h[..., :-self.pad, :-self.pad]
        return self.proj(h)


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())


class UNet(nn.Module):
    def __init__(self, in_channels: int = 11, out_channels: int = 1, base: int = 32, depth: int = 4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList()
        c = in_channels + 2
        for co in ch:
            self.down.append(_block(c, co))
            c = co
        self.mid = _block(c, c)
        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.upconv.append(nn.ConvTranspose2d(c, co, 2, stride=2))
            self.up.append(_block(2 * co, co))
            c = co
        self.out = nn.Conv2d(c, out_channels, 1)

    def forward(self, x):
        h = _coords(x)
        skips = []
        for i, d in enumerate(self.down):
            h = d(h)
            if i < len(self.down) - 1:
                skips.append(h)
                h = F.max_pool2d(h, 2)
        h = self.mid(h)
        for uc, u in zip(self.upconv, self.up):
            h = uc(h)
            h = u(torch.cat([h, skips.pop()], dim=1))
        return self.out(h)


MODELS = {"fno": FNO2d, "unet": UNet}


def build_model(name: str, **kw) -> nn.Module:
    return MODELS[name](**kw)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
