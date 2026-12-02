"""
Cyclic envelope — point-wise confidence band around the cyclic template.

The envelope is built from training cycles:
    low[k]  = mean[k] - n_std * std[k]
    high[k] = mean[k] + n_std * std[k]

For each test cycle, we count the fraction of phase points that fall
outside the envelope and compare that fraction to a threshold.

Public API
----------
build_cyclic_envelope
envelope_violation_per_cycle
envelope_detect
EnvelopeResult
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from periodic_CALM.src.calm import cyclic_std, cyclic_template


@dataclass
class EnvelopeResult:
    """Fitted cyclic envelope parameters."""

    template: np.ndarray  # (cycle_length,) — phase-synchronous mean
    std: np.ndarray  # (cycle_length,) — phase-wise std
    low: np.ndarray  # (cycle_length,) — lower band
    high: np.ndarray  # (cycle_length,) — upper band
    n_std: float  # band half-width in units of std


def build_cyclic_envelope(
    train_cycles: np.ndarray,
    n_std: float = 3.0,
) -> EnvelopeResult:
    """
    Construct a point-wise envelope from training cycles.

    Parameters
    ----------
    train_cycles : (n_cycles, cycle_length)
    n_std        : half-width of the band in standard deviations

    Returns
    -------
    EnvelopeResult
    """
    template = cyclic_template(train_cycles)
    std = cyclic_std(train_cycles)
    return EnvelopeResult(
        template=template,
        std=std,
        low=template - n_std * std,
        high=template + n_std * std,
        n_std=n_std,
    )


def envelope_violation_per_cycle(
    cycles: np.ndarray,
    envelope: EnvelopeResult,
) -> np.ndarray:
    """
    Fraction of phase points outside the envelope, per cycle.

    Parameters
    ----------
    cycles   : (n_cycles, cycle_length)
    envelope : EnvelopeResult fitted on training data

    Returns
    -------
    violation_fractions : (n_cycles,)  — values in [0, 1]
    """
    outside = (cycles < envelope.low) | (cycles > envelope.high)
    return outside.mean(axis=1)


def envelope_detect(
    violation_fractions: np.ndarray,
    threshold: float = 0.05,
) -> np.ndarray:
    """
    Binary anomaly flags: True where violation fraction > threshold.

    Parameters
    ----------
    violation_fractions : (n_cycles,)
    threshold           : allowed fraction of out-of-band points (default 5 %)

    Returns
    -------
    anomaly : (n_cycles,) bool
    """
    return violation_fractions > threshold
