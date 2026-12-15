"""Neural-operator thermal surrogate for chip placement.

The learned operator maps fields on the die to the temperature field:

    (power density q, in-plane conductance G = k*t, heat-sink coupling h, die mask)
        -> temperature rise theta = T - T_amb

governed by the steady 2D "compact" die model

    -div(G grad theta) + h * theta = q      on the die,
    G d(theta)/dn = 0                      on the die edges (adiabatic sides).
"""

from .representation import (
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    ThermalProblem,
    ThermalSolution,
    from_network_output,
)
from .solver import solve
from .layouts import GeneratorConfig, generate_problem

__all__ = [
    "INPUT_CHANNELS",
    "OUTPUT_CHANNELS",
    "ThermalProblem",
    "ThermalSolution",
    "from_network_output",
    "solve",
    "GeneratorConfig",
    "generate_problem",
]
