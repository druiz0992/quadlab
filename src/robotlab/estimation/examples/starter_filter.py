"""Starting point for your first filter (docs/10_first_filter.md).

Copy it to ``estimation/my_filter.py`` and improve the copy. It already runs,
but it is naive: it believes every GPS fix and ignores the IMU.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from robotlab.core.measurements import EstimatedState
from robotlab.estimation.filter.measurements import GpsFix, ImuInput
from robotlab.estimation.interface import Innovation


class MyFilter:
    """Position, velocity, and attitude from the IMU and GPS."""

    def __init__(self, options: Mapping[str, Any]) -> None:
        self.position = np.zeros(3)  # m: east, north, up
        self.velocity = np.zeros(3)  # m/s: east, north, up
        self.attitude = np.array([0.0, 0.0, 0.0, 1.0])  # x, y, z, w: level

    def predict_imu(self, imu: ImuInput, dt_s: float) -> None:
        """Called for every IMU reading: move the state ``dt_s`` seconds ahead.

        ``imu.specific_force_mps2`` and ``imu.angular_rate_rad_s`` are in body
        axes. Now this does nothing, so the estimate stands still.
        """

    def update_gps(self, fix: GpsFix) -> Innovation | None:
        """Called for every GPS fix: correct the state.

        Returning None is fine to begin with. A Kalman filter returns an
        ``Innovation`` instead, so that its consistency can be checked.
        """
        self.position = np.array(fix.position_enu_m)
        return None

    def state(self) -> EstimatedState:
        """The current estimate; called after every step."""
        return EstimatedState(
            position_m=self.position,
            velocity_mps=self.velocity,
            quaternion_xyzw=self.attitude,
        )
