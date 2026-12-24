"""Example position loop with an integral term, for the ``cascaded`` controller.

It shows how to replace one part (control/cascade.py) and keep the others::

    {"algorithms": {"controller": "cascaded",
                    "controller_options": {
                        "position_loop": "robotlab.control.examples.integral_position_loop:IntegralPositionLoop"}}}

The built-in loop leaves a constant error in steady wind, because a constant
push needs a constant answer. Here the answer grows as long as there is an
error: a_i ← a_i + Ki · error · dt, limited to ``max_integral_mps2``. That is
added to the built-in loop's acceleration.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...core.algorithms import AlgorithmContext
from ..cascade import AttitudeSetpoint
from ..interface import ControlState
from ..manual_loops import DEFAULT_GAINS, ManualPositionLoop
from ..references import ReferencePoint
from ..requests import FlightCommand

DEFAULTS = dict(integral_gain=0.5, max_integral_mps2=2.0)  # 1/s³, m/s²


class IntegralPositionLoop:
    """The built-in position loop plus an integral term (see module docs).

    ``options``: ``integral_gain``, ``max_integral_mps2``, and any gain of the
    ``controller`` section."""

    def __init__(self, context: AlgorithmContext, options: Mapping[str, Any]) -> None:
        unknown = set(options) - set(DEFAULTS) - set(DEFAULT_GAINS)
        if unknown:
            raise ValueError(f"IntegralPositionLoop: unknown options {sorted(unknown)}")
        own = {**DEFAULTS, **{k: v for k, v in options.items() if k in DEFAULTS}}
        gains = {k: v for k, v in options.items() if k in DEFAULT_GAINS}
        self._inner = ManualPositionLoop(context, {**DEFAULT_GAINS, **gains})
        self._gain = float(own["integral_gain"])
        self._limit = float(own["max_integral_mps2"])
        self._integral = np.zeros(3)

    @property
    def setpoint_m(self) -> NDArray[np.float64] | None:
        return self._inner.setpoint_m

    def allow_landing(self) -> None:
        self._inner.allow_landing()

    def update(
        self,
        state: ControlState,
        request: FlightCommand | ReferencePoint,
        dt_s: float,
    ) -> AttitudeSetpoint:
        setpoint = self._inner.update(state, request, dt_s)
        target = self._inner.setpoint_m
        assert target is not None  # set by the update above
        self._integral += self._gain * (target - state.position_m) * dt_s
        self._integral = np.clip(self._integral, -self._limit, self._limit)
        acceleration = setpoint.specific_force_mps2 - [0, 0, 9.81] + self._integral
        return self._inner.setpoint_for(acceleration, setpoint.yaw_rate_rad_s)

    def summary(self) -> dict[str, Any]:
        return dict(integral_mps2=self._integral.tolist())
