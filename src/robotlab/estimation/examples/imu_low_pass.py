"""Example smoothing filter: a first-order low-pass for the IMU.

It follows slow changes and suppresses fast ones, such as vibration::

    y ← y + α (x − y),   α = dt / (τ + dt),   τ = 1 / (2π · cutoff_hz)

A lower ``cutoff_hz`` is smoother, but later: the output lags by about τ. At
30 Hz that is 5 ms. Too much lag makes a drone unstable.

Select it with ``algorithms.sensor_filters`` (estimation/smoothing.py) as
``"robotlab.estimation.examples.imu_low_pass:ImuLowPass"``.
"""

from collections.abc import Mapping
import math
from typing import Any

import numpy as np

from ...core.algorithms import AlgorithmContext
from ...core.measurements import ImuReading
from ..smoothing import with_imu_values


class ImuLowPass:
    """See module docs. Option: ``cutoff_hz`` (default 30)."""

    def __init__(self, context: AlgorithmContext, options: Mapping[str, Any]) -> None:
        unknown = set(options) - {"cutoff_hz"}
        if unknown:
            raise ValueError(f"ImuLowPass: unknown options {sorted(unknown)}")
        cutoff_hz = float(options.get("cutoff_hz", 30.0))
        if not (math.isfinite(cutoff_hz) and cutoff_hz > 0):
            raise ValueError("ImuLowPass: cutoff_hz must be positive")
        self._tau_s = 1 / (2 * math.pi * cutoff_hz)
        self._output: np.ndarray | None = None
        self._last_ns = 0

    def apply(self, reading: ImuReading, sim_time_ns: int) -> ImuReading:
        """Smooth force and turn rate; the first reading passes unchanged."""
        values = np.concatenate(
            (reading.best_specific_force_mps2, reading.best_angular_rate_rad_s)
        )
        if self._output is None:
            self._output = values
        else:
            dt_s = (sim_time_ns - self._last_ns) * 1e-9
            alpha = dt_s / (self._tau_s + dt_s)
            self._output = self._output + alpha * (values - self._output)
        self._last_ns = sim_time_ns
        return with_imu_values(reading, self._output[:3], self._output[3:])
