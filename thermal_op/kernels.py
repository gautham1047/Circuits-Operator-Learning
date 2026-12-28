"""Spectral view of the two placement forces: density (Poisson) and heat.

Both penalties are quadratic energies of a charge map c(x) (cell area per bin
area for density, cell power per bin area for heat):

    E = 1/2 sum_k K(k) |c_k|^2,     force on cell i = -c_i grad(K * c)(x_i)

    density (ePlace):   K(k) = 1 / k^2
    heat:               K(k) = Z(k), the package's surface thermal impedance

Z(k) is the temperature amplitude per unit power density for a cosine power
pattern of wavenumber k. A cosine-shaped excess of cells of wavenumber k decays
at a rate proportional to k^2 K(k) (`stiffness`): constant for density, so all
wavelengths flatten together, and scale dependent for heat.
"""

from __future__ import annotations

import numpy as np

CU = 400.0


def _layers(p):
    """(thickness, conductivity) top to bottom, and the sink-to-ambient resistance per area."""
    return ([(p["t_die"], p["k_die"]), (p["t_tim"], p["k_tim"]), (p["t_spr"], CU), (p["t_sink"], CU)],
            p["r_convec"] * p["side_sink"] ** 2)


def impedance_compact(k, p):
    """Z(k) [m^2 K/W] of StackModel's layer network, laterally infinite layers."""
    k = np.asarray(k, float)
    layers, z = _layers(p)
    for t, kap in reversed(layers):
        z = 1.0 / (kap * t * k ** 2 + 1.0 / (t / kap + z))
    return z


def impedance_3d(k, p):
    """Z(k) with the exact 3D conduction solution in every layer (heat enters the die's top face)."""
    k = np.maximum(np.asarray(k, float), 1e-9)
    layers, z = _layers(p)
    for t, kap in reversed(layers):
        th = np.tanh(k * t)
        z = (z * kap * k + th) / (kap * k * (1.0 + z * kap * k * th))
    return z


def impedance_thin_die(k, p):
    """Single-sheet approximation 1 / (kappa t k^2 + h), h = everything below the die in series."""
    layers, z = _layers(p)
    h = 1.0 / (sum(t / kap for t, kap in layers) + z)
    return 1.0 / (p["k_die"] * p["t_die"] * np.asarray(k, float) ** 2 + h)


def stiffness(k, Z, p):
    """k^2 Z(k) scaled so that the thin-die, short-wavelength limit is 1 (density is 1 at every k)."""
    return p["k_die"] * p["t_die"] * np.asarray(k, float) ** 2 * Z
