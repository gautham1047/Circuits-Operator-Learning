"""This repository's operator (thermal_op.models.FNO2d) as an OpenTherm model.

Copied into an OpenTherm checkout as model/ThermalFNO.py by install.py. Contract:
(B, Y, X, 1, P) -> (B, Y, X, 1), P in {3, 4, 7}. Same architecture as in
thermal_op/models.py: 2D, zero-padded, four Fourier layers, 16 modes, width 48.
OpenTherm normalizes inputs and outputs per channel, so the exact power scaling
used in our own training is not applied here.
"""
import torch
import torch.nn as nn

from thermal_op.models import FNO2d


class ThermalFNO(nn.Module):
    def __init__(self, in_channels, width=48, modes=16, layers=4, pad=8):
        super().__init__()
        self.net = FNO2d(in_channels=in_channels, width=width, modes=modes, layers=layers, pad=pad)

    def forward(self, x):
        if x.shape[3] != 1:
            raise ValueError("expects one layer (Z = 1)")
        return self.net(x.squeeze(3).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
