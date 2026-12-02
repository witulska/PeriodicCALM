"""Small, reproducible data generators used by ``examples.ipynb``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SignalExample:
    """A clean signal, its contaminated version, and the true labels."""

    clean: np.ndarray
    contaminated: np.ndarray
    labels: np.ndarray
    cycle_length: int


def generate_par_data(
    n_samples: int = 2400,
    period: int = 12,
    contamination_probability: float = 0.02,
    seed: int = 7,
) -> SignalExample:
    """Generate a periodic PAR(1) signal with additive point anomalies."""
    rng = np.random.default_rng(seed)
    innovations = rng.normal(0.0, 0.25, size=n_samples)
    coefficient = 0.5 + 0.3 * np.sin(2 * np.pi * np.arange(n_samples) / period)
    clean = np.zeros(n_samples, dtype=float)
    for index in range(1, n_samples):
        clean[index] = coefficient[index] * clean[index - 1] + innovations[index]

    labels = rng.binomial(1, contamination_probability, size=n_samples).astype(bool)
    amplitudes = rng.uniform(2.0, 5.0, size=n_samples)
    contaminated = clean + amplitudes * labels
    return SignalExample(clean, contaminated, labels, period)


def _generate_arma(
    n_samples: int,
    rng: np.random.Generator,
    noise_std: float = 0.25,
) -> np.ndarray:
    """Generate a short stable ARMA-like background without external packages."""
    burn_in = 100
    noise = rng.normal(0.0, noise_std, size=n_samples + burn_in)
    signal = np.zeros(n_samples + burn_in, dtype=float)
    for index in range(2, len(signal)):
        signal[index] = (
            0.5 * signal[index - 1]
            - 0.2 * signal[index - 2]
            + 0.3 * noise[index - 1]
            + noise[index]
        )
    return signal[burn_in:]


def generate_oscillator_data(
    n_samples: int = 2400,
    cycle_length: int = 24,
    contamination_probability: float = 0.015,
    seed: int = 17,
) -> SignalExample:
    """Generate an ARMA background with periodic damped oscillator bursts."""
    rng = np.random.default_rng(seed)
    clean = _generate_arma(n_samples, rng)

    burst_length = max(4, cycle_length // 2)
    burst_time = np.arange(burst_length, dtype=float)
    burst = (
        1.5
        * np.exp(-burst_time / max(1.0, burst_length / 3))
        * np.sin(2 * np.pi * burst_time / max(2.0, burst_length / 4))
    )
    for start in range(0, n_samples, cycle_length):
        stop = min(n_samples, start + burst_length)
        clean[start:stop] += burst[: stop - start]

    labels = rng.binomial(1, contamination_probability, size=n_samples).astype(bool)
    replacement_values = rng.uniform(3.0, 7.0, size=n_samples)
    contaminated = np.where(labels, replacement_values, clean)
    return SignalExample(clean, contaminated, labels, cycle_length)
