"""
AnomalyDetector — unified CALM + cyclic-envelope anomaly detector.

Training flow
-------------
1. ``fit(train_data)``
   a. Extract cycles from training signal.
   b. Run CALM: compute cyclic template and per-cycle scores; derive threshold.
   c. Build cyclic envelope (point-wise confidence band) from training cycles.

Testing flow
------------
2. ``predict(test_data)``
   a. Extract cycles from test signal.
   b. Compute CALM scores → compare against fitted threshold.
   c. Compute envelope violation fractions → compare against envelope threshold.
   d. Combine both signals into a single anomaly flag.

Public API
----------
AnomalyDetector
DetectionResult
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None  # type: ignore[assignment]

from periodic_CALM.src.calm import (
    calm_detect,
    calm_score_per_cycle,
    calm_threshold_from_training,
    cyclic_template,
)
from periodic_CALM.src.envelope import (
    EnvelopeResult,
    build_cyclic_envelope,
    envelope_detect,
    envelope_violation_per_cycle,
)
from periodic_CALM.utils.signal_utils import extract_cycles

DecisionLevel = Literal["observation", "cycle"]


# =========================================================
# RESULT CONTAINER
# =========================================================


@dataclass
class DetectionResult:
    """Anomaly detection results at observation and cycle levels."""

    decision_level: DecisionLevel
    observation_idx: np.ndarray
    anomaly: np.ndarray
    cycle_idx: np.ndarray
    calm_score: np.ndarray
    calm_anomaly: np.ndarray
    envelope_violation: np.ndarray
    envelope_anomaly: np.ndarray
    cycle_anomaly: np.ndarray
    observation_calm_score: np.ndarray
    observation_calm_anomaly: np.ndarray
    observation_envelope_violation: np.ndarray
    observation_envelope_anomaly: np.ndarray
    observation_anomaly: np.ndarray
    calm_threshold: float
    envelope_threshold: float

    def to_dataframe(self, level: DecisionLevel | None = None) -> pd.DataFrame:
        """Return tidy results for ``level`` or the selected decision level."""
        selected_level = level or self.decision_level
        if selected_level == "observation":
            return pd.DataFrame(
                {
                    "observation_idx": self.observation_idx,
                    "calm_score": self.observation_calm_score,
                    "calm_anomaly": self.observation_calm_anomaly,
                    "envelope_violation": self.observation_envelope_violation,
                    "envelope_anomaly": self.observation_envelope_anomaly,
                    "anomaly": self.observation_anomaly,
                }
            )
        if selected_level == "cycle":
            anomaly = self.anomaly if self.decision_level == "cycle" else self.cycle_anomaly
            return pd.DataFrame(
                {
                    "cycle_idx": self.cycle_idx,
                    "calm_score": self.calm_score,
                    "calm_anomaly": self.calm_anomaly,
                    "envelope_violation": self.envelope_violation,
                    "envelope_anomaly": self.envelope_anomaly,
                    "anomaly": anomaly,
                }
            )
        raise ValueError("level must be 'observation' or 'cycle'.")


# =========================================================
# DETECTOR
# =========================================================


class AnomalyDetector:
    """
    Two-stage anomaly detector for periodic signals.

    Stage 1 — CALM (Cyclic Amplitude Level Monitoring):
        Computes a phase-synchronous template from training data and flags
        test cycles whose mean absolute deviation exceeds a learned threshold.

    Stage 2 — Cyclic envelope:
        Builds a point-wise confidence band (mean ± n_std * std) from training
        cycles and flags test cycles with too many out-of-band phase points.

    Parameters
    ----------
    cycle_length : int
        Number of samples per cycle. Must divide the signal length evenly.

    calm_n_std : float
        Threshold = mean(train_scores) + calm_n_std * std(train_scores).
        Controls how permissive the CALM stage is on unseen data.

    envelope_n_std : float
        Half-width of the cyclic envelope in units of per-phase standard
        deviations. Larger values → wider band → fewer false positives.

    envelope_threshold : float
        Maximum allowed fraction of out-of-band phase points before a cycle
        is flagged (e.g. 0.05 means up to 5 % of points may violate).

    decision_level : {"observation", "cycle"}
        Level used by ``predict`` and ``DetectionResult.anomaly``.
        ``"observation"`` is the default and returns one decision per sample.

    combination : {"any", "periodic_calm", "calm", "envelope"}
        How to combine the two anomaly signals:
        - ``"any"``      — flag if *either* stage raises an alert  (union)
        - ``"periodic_calm"``     — flag only if *both* stages raise an alert (intersection)
        - ``"calm"``     — use CALM stage only
        - ``"envelope"`` — use envelope stage only

    Examples
    --------
    >>> from periodic_CALM.src.detector import AnomalyDetector
    >>> detector = AnomalyDetector(cycle_length=365)
    >>> result = detector.fit(train_signal).predict(test_signal)
    >>> print(result.to_dataframe())
    """

    def __init__(
        self,
        cycle_length: int,
        calm_n_std: float = 3.0,
        envelope_n_std: float = 3.0,
        envelope_threshold: float = 0.05,
        combination: Literal["any", "periodic_calm", "calm", "envelope"] = "periodic_calm",
        decision_level: DecisionLevel = "observation",
    ) -> None:
        if cycle_length < 2:
            raise ValueError("cycle_length must be at least 2.")
        if calm_n_std <= 0 or envelope_n_std <= 0:
            raise ValueError("n_std parameters must be positive.")
        if not 0.0 < envelope_threshold <= 1.0:
            raise ValueError("envelope_threshold must be in (0, 1].")
        if combination not in {"any", "periodic_calm", "calm", "envelope"}:
            raise ValueError("combination must be 'any' | 'periodic_calm' | 'calm' | 'envelope'.")
        if decision_level not in {"observation", "cycle"}:
            raise ValueError("decision_level must be 'observation' or 'cycle'.")

        self.cycle_length = cycle_length
        self.calm_n_std = calm_n_std
        self.envelope_n_std = envelope_n_std
        self.envelope_threshold = envelope_threshold
        self.combination = combination
        self.decision_level = decision_level

        # Fitted state (populated by fit())
        self._template: np.ndarray | None = None
        self._calm_threshold: float | None = None
        self._observation_calm_threshold: float | None = None
        self._envelope: EnvelopeResult | None = None
        self._train_calm_scores: np.ndarray | None = None

    # ----------------------------------------------------------
    # FIT
    # ----------------------------------------------------------

    def fit(self, train_data: np.ndarray) -> "AnomalyDetector":
        """
        Fit the detector on healthy training data.

        Parameters
        ----------
        train_data : 1-D array of length >= cycle_length

        Returns
        -------
        self
        """
        train_cycles = extract_cycles(np.asarray(train_data, dtype=float), self.cycle_length)

        # ── Stage 1: CALM ─────────────────────────────────────────────────
        self._template = cyclic_template(train_cycles)
        self._train_calm_scores = calm_score_per_cycle(train_cycles, self._template)
        self._calm_threshold = calm_threshold_from_training(
            self._train_calm_scores, n_std=self.calm_n_std
        )
        pointwise_deviation = np.abs(train_cycles - self._template).ravel()
        self._observation_calm_threshold = calm_threshold_from_training(
            pointwise_deviation, n_std=self.calm_n_std
        )

        # ── Stage 2: cyclic envelope ──────────────────────────────────────
        self._envelope = build_cyclic_envelope(train_cycles, n_std=self.envelope_n_std)

        return self

    # ----------------------------------------------------------
    # PREDICT
    # ----------------------------------------------------------

    def predict(
        self,
        test_data: np.ndarray,
        decision_level: DecisionLevel | None = None,
    ) -> DetectionResult:
        """Detect anomalies at observation level or cycle level.

        Trailing samples that do not form a complete cycle are ignored.  The
        selected level defaults to the value passed to the constructor and
        can be overridden for one prediction.
        """
        self._check_is_fitted()
        selected_level = decision_level or self.decision_level
        if selected_level not in {"observation", "cycle"}:
            raise ValueError("decision_level must be 'observation' or 'cycle'.")

        test_cycles = extract_cycles(np.asarray(test_data, dtype=float), self.cycle_length)
        n_cycles = len(test_cycles)
        n_observations = n_cycles * self.cycle_length
        observations = test_cycles.reshape(-1)

        # ── Cycle-level diagnostics ───────────────────────────────────────
        calm_scores = calm_score_per_cycle(test_cycles, self._template)
        calm_flags = calm_detect(calm_scores, self._calm_threshold)
        violations = envelope_violation_per_cycle(test_cycles, self._envelope)
        env_flags = envelope_detect(violations, threshold=self.envelope_threshold)
        cycle_combined = _combine_flags(calm_flags, env_flags, combination=self.combination)

        # ── Observation-level diagnostics ─────────────────────────────────
        template = np.tile(self._template, n_cycles)
        low = np.tile(self._envelope.low, n_cycles)
        high = np.tile(self._envelope.high, n_cycles)
        observation_calm_score = np.abs(observations - template)
        observation_calm_flags = calm_detect(
            observation_calm_score,
            self._observation_calm_threshold,
        )
        observation_outside = (observations < low) | (observations > high)
        observation_violations = observation_outside.astype(float)
        observation_combined = _combine_flags(
            observation_calm_flags,
            observation_outside,
            combination=self.combination,
        )

        selected_anomaly = (
            observation_combined if selected_level == "observation" else cycle_combined
        )
        selected_threshold = (
            self._observation_calm_threshold
            if selected_level == "observation"
            else self._calm_threshold
        )
        return DetectionResult(
            decision_level=selected_level,
            observation_idx=np.arange(n_observations),
            anomaly=selected_anomaly,
            cycle_idx=np.arange(n_cycles),
            calm_score=calm_scores,
            calm_anomaly=calm_flags,
            envelope_violation=violations,
            envelope_anomaly=env_flags,
            cycle_anomaly=cycle_combined,
            observation_calm_score=observation_calm_score,
            observation_calm_anomaly=observation_calm_flags,
            observation_envelope_violation=observation_violations,
            observation_envelope_anomaly=observation_outside,
            observation_anomaly=observation_combined,
            calm_threshold=selected_threshold,
            envelope_threshold=self.envelope_threshold,
        )

    def fit_predict(
        self,
        train_data: np.ndarray,
        test_data: np.ndarray,
        decision_level: DecisionLevel | None = None,
    ) -> DetectionResult:
        """Convenience: fit on *train_data*, then predict on *test_data*."""
        return self.fit(train_data).predict(test_data, decision_level=decision_level)

    # ----------------------------------------------------------
    # PLOTS
    # ----------------------------------------------------------

    def plot_template(self, show: bool = True) -> None:
        """
        Plot the fitted cyclic template with the envelope band.
        Requires matplotlib.
        """
        self._check_is_fitted()
        _require_plt()

        phase = np.arange(self.cycle_length)
        fig, ax = plt.subplots(figsize=(12, 4))

        ax.fill_between(
            phase,
            self._envelope.low,
            self._envelope.high,
            alpha=0.25,
            color="steelblue",
            label=f"Envelope (±{self._envelope.n_std:.1f}σ)",
        )
        ax.plot(phase, self._template, color="steelblue", linewidth=2, label="Template (mean)")
        ax.set_xlabel("Phase index")
        ax.set_ylabel("Amplitude")
        ax.set_title("Cyclic template and envelope (fitted on training data)")
        ax.legend()
        plt.tight_layout()
        if show:
            plt.show()

    def plot_result(
        self,
        test_data: np.ndarray,
        result: DetectionResult,
        show: bool = True,
    ) -> None:
        """
        Three-panel plot:
        1. Test signal with anomalous cycles highlighted.
        2. CALM scores with threshold line.
        3. Envelope violation fractions with threshold line.

        Parameters
        ----------
        test_data : original 1-D test signal (same array passed to predict)
        result    : DetectionResult returned by predict
        """
        _require_plt()

        cl = self.cycle_length
        test_data = np.asarray(test_data, dtype=float)
        n_cycles = len(result.cycle_idx)

        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)

        # ── Panel 1: raw signal ────────────────────────────────────────────
        ax = axes[0]
        ax.plot(test_data[: n_cycles * cl], color="steelblue", linewidth=0.8, label="Test signal")

        for ci in result.cycle_idx[result.cycle_anomaly]:
            ax.axvspan(ci * cl, (ci + 1) * cl, color="red", alpha=0.25)

        ax.set_title("Test signal — anomalous cycles in red")
        ax.set_xlabel("Sample index")
        ax.set_ylabel("Amplitude")

        # ── Panel 2: CALM scores ───────────────────────────────────────────
        ax = axes[1]
        ax.plot(
            result.cycle_idx,
            result.calm_score,
            marker="o",
            ms=4,
            color="darkorange",
            label="CALM score",
        )
        ax.axhline(
            self._calm_threshold,
            color="red",
            linestyle="--",
            label=f"Threshold ({self._calm_threshold:.4f})",
        )
        ax.scatter(
            result.cycle_idx[result.calm_anomaly],
            result.calm_score[result.calm_anomaly],
            color="red",
            s=60,
            zorder=5,
            label="CALM anomaly",
        )
        ax.set_title("CALM scores per cycle")
        ax.set_xlabel("Cycle index")
        ax.set_ylabel("Mean |deviation|")
        ax.legend()

        # ── Panel 3: envelope violations ──────────────────────────────────
        ax = axes[2]
        ax.bar(
            result.cycle_idx,
            result.envelope_violation,
            color="steelblue",
            alpha=0.7,
            label="Violation fraction",
        )
        ax.axhline(
            result.envelope_threshold,
            color="red",
            linestyle="--",
            label=f"Threshold ({result.envelope_threshold:.2f})",
        )
        ax.set_title("Envelope violation fraction per cycle")
        ax.set_xlabel("Cycle index")
        ax.set_ylabel("Fraction out-of-band")
        ax.legend()

        plt.tight_layout()
        if show:
            plt.show()

    # ----------------------------------------------------------
    # INTERNALS
    # ----------------------------------------------------------

    def _check_is_fitted(self) -> None:
        if self._template is None:
            raise RuntimeError("Call fit() before predict().")

    @property
    def template_(self) -> np.ndarray:
        self._check_is_fitted()
        return self._template

    @property
    def calm_threshold_(self) -> float:
        self._check_is_fitted()
        return self._calm_threshold

    @property
    def observation_calm_threshold_(self) -> float:
        self._check_is_fitted()
        return self._observation_calm_threshold

    @property
    def envelope_(self) -> EnvelopeResult:
        self._check_is_fitted()
        return self._envelope

    @property
    def train_calm_scores_(self) -> np.ndarray:
        self._check_is_fitted()
        return self._train_calm_scores

    def __repr__(self) -> str:
        return (
            f"AnomalyDetector("
            f"cycle_length={self.cycle_length}, "
            f"calm_n_std={self.calm_n_std}, "
            f"envelope_n_std={self.envelope_n_std}, "
            f"envelope_threshold={self.envelope_threshold}, "
            f"decision_level={self.decision_level!r}, "
            f"combination={self.combination!r})"
        )


# =========================================================
# HELPERS
# =========================================================


def _require_plt() -> None:
    if plt is None:
        raise ImportError("matplotlib is required for plotting.")


def _combine_flags(
    calm_flags: np.ndarray,
    envelope_flags: np.ndarray,
    *,
    combination: Literal["any", "periodic_calm", "calm", "envelope"],
) -> np.ndarray:
    if combination == "any":
        return calm_flags | envelope_flags
    if combination == "periodic_calm":
        return calm_flags & envelope_flags
    if combination == "calm":
        return calm_flags
    return envelope_flags
