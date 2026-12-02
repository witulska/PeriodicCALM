"""
CALM — Cyclic Amplitude Level Monitoring core functions.

The algorithm works on a matrix of shape (n_cycles, cycle_length):

1. Learn a **cyclic template** = phase-synchronous mean over training cycles.
2. Compute a **CALM score** per cycle = mean absolute deviation from the template.
3. Derive a **threshold** from training scores so healthy cycles sit below it.
4. Flag anomalies when the test CALM score exceeds the threshold.

Public API
----------
cyclic_template
calm_score_per_cycle
calm_threshold_from_training
calm_detect
"""

from __future__ import annotations

import numpy as np


def cyclic_template(train_cycles: np.ndarray) -> np.ndarray:
    """
    Phase-synchronous average (template) from training cycles.

    Parameters
    ----------
    train_cycles : (n_cycles, cycle_length)

    Returns
    -------
    template : (cycle_length,)
    """
    return train_cycles.mean(axis=0)


def cyclic_std(train_cycles: np.ndarray) -> np.ndarray:
    """
    Phase-wise standard deviation from training cycles.

    Returns
    -------
    std : (cycle_length,)
    """
    return train_cycles.std(axis=0, ddof=1)


def calm_score_per_cycle(
    cycles: np.ndarray,
    template: np.ndarray,
) -> np.ndarray:
    """
    CALM score for each cycle = mean absolute deviation from the template.

    Parameters
    ----------
    cycles   : (n_cycles, cycle_length)
    template : (cycle_length,)

    Returns
    -------
    scores : (n_cycles,)  — non-negative floats
    """
    return np.mean(np.abs(cycles - template), axis=1)


def calm_threshold_from_training(
    train_scores: np.ndarray,
    n_std: float = 3.0,
) -> float:
    """
    Derive a CALM anomaly threshold from training scores.

    threshold = mean(train_scores) + n_std * std(train_scores)

    Parameters
    ----------
    train_scores : (n_train_cycles,)
    n_std        : multiplier for the standard deviation term
    """
    return float(train_scores.mean() + n_std * train_scores.std(ddof=1))


def calm_detect(
    scores: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """
    Binary anomaly flags: True where score > threshold.

    Parameters
    ----------
    scores    : (n_cycles,)
    threshold : scalar

    Returns
    -------
    anomaly : (n_cycles,) bool
    """
    return scores > threshold
