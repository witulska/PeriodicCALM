"""
Signal utilities shared across periodic_CALM modules.

Public API
----------
generate_cyclic_data
extract_cycles
n_full_cycles
phase_axis
"""

from __future__ import annotations

import numpy as np


def generate_cyclic_data(
    n_points: int = 365,
    noise_std: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, y) where y = sin(x) + Gaussian noise."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    y = np.sin(x) + rng.normal(0, noise_std, size=n_points)
    return x, y


def n_full_cycles(signal: np.ndarray, cycle_length: int) -> int:
    """Number of complete cycles that fit in *signal*."""
    return len(signal) // cycle_length


def extract_cycles(signal: np.ndarray, cycle_length: int) -> np.ndarray:
    """
    Reshape *signal* into a (n_cycles, cycle_length) matrix.

    Only full cycles are kept; any trailing samples are discarded.
    """
    signal = np.asarray(signal, dtype=float)
    nc = n_full_cycles(signal, cycle_length)
    if nc == 0:
        raise ValueError(
            f"Signal length {len(signal)} is shorter than cycle_length {cycle_length}."
        )
    return signal[: nc * cycle_length].reshape(nc, cycle_length)


def phase_axis(cycle_length: int) -> np.ndarray:
    """Return phase indices [0, 1, ..., cycle_length-1]."""
    return np.arange(cycle_length)
