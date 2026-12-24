"""The built-in drone controller: follows sticks or a mission.

The maths is in ``manual_loops.py``, in three parts that can be replaced one
by one (``cascade.py``). ``ManualController`` joins them for code that has
plain arrays; ``ManualRotorController`` is the plug-in for flights.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.algorithms import AlgorithmContext
from ..core.measurements import GpsReading
from ..core.vehicle import DEFAULT_DRONE, DroneProperties
from .cascade import AttitudeSetpoint
from .interface import ControlState
from .manual_loops import (
    DEFAULT_GAINS,
    LeastSquaresMixer,
    ManualAttitudeLoop,
    ManualPositionLoop,
)
from .references import ReferencePoint
from .requests import FlightCommand

__all__ = ["FlightCommand", "ManualController", "ManualRotorController"]


class ManualController:
    """Keys move position/yaw setpoints; feedback stabilizes the drone.

    Inputs are explicit world position/velocity, xyzw attitude, and body rates.
    ``settings`` are the gains (the ``controller`` section).
    """

    def __init__(
        self,
        properties: DroneProperties = DEFAULT_DRONE,
        settings: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings or dict(DEFAULT_GAINS)
        self.properties = properties
        context = AlgorithmContext(GpsReading(0, 0, 0), properties)
        self._position_loop = ManualPositionLoop(context, self.settings)
        self._attitude_loop = ManualAttitudeLoop(context, self.settings)
        self._mixer = LeastSquaresMixer(context)
        self.saturated = False
        # Attitude setpoint held between position-loop updates.
        self._setpoint: AttitudeSetpoint | None = None

    @property
    def target(self) -> NDArray[np.float64] | None:
        """Position setpoint (m, world), None before the first update."""
        return self._position_loop.target

    @property
    def yaw(self) -> float:
        """Heading setpoint (rad)."""
        return self._position_loop.yaw

    @property
    def landing(self) -> bool:
        return self._position_loop.landing

    @property
    def allocation(self) -> NDArray[np.float64]:
        """Rotor thrusts → thrust, roll, pitch, and yaw (4×n)."""
        return self._mixer.allocation

    def update(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        quaternion: ArrayLike,
        body_rates: ArrayLike,
        command: FlightCommand,
        dt: float,
    ) -> NDArray[np.float64]:
        """Run the position loop then the attitude loop; return rotor thrusts (N)."""
        self.update_position(position, velocity, quaternion, command, dt)
        return self.update_attitude(quaternion, body_rates)

    def allow_landing(self) -> None:
        """Let descent continue below ``min_altitude_m`` (landing sequences)."""
        self._position_loop.allow_landing()

    def update_position(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        quaternion: ArrayLike,
        command: FlightCommand,
        dt: float,
    ) -> None:
        """Outer loop for pilot sticks. dt is the time since the previous
        position update, in (0, 0.1] seconds."""
        state = _state(position, velocity, quaternion)
        self._setpoint = self._position_loop.update(state, command, dt)

    def update_position_reference(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        quaternion: ArrayLike,
        reference: ReferencePoint,
    ) -> None:
        """Outer loop tracking a ``ReferencePoint`` (control/references.py)."""
        state = _state(position, velocity, quaternion)
        self._setpoint = self._position_loop.update(state, reference, 0.0)

    def update_attitude(
        self, quaternion: ArrayLike, body_rates: ArrayLike
    ) -> NDArray[np.float64]:
        """Inner loop: track the held attitude setpoint; return rotor thrusts (N).

        Requires at least one prior ``update_position`` call.
        """
        if self._setpoint is None:
            raise RuntimeError("update_position must run before update_attitude")
        zero = np.zeros(3)
        state = _state(zero, zero, quaternion, body_rates)
        wrench = self._attitude_loop.update(state, self._setpoint, 0.0)
        thrusts, self.saturated = self._mixer.mix(wrench)
        return thrusts


def _state(
    position: ArrayLike,
    velocity: ArrayLike,
    quaternion: ArrayLike,
    body_rates: ArrayLike = (0.0, 0.0, 0.0),
) -> ControlState:
    return ControlState(
        0,
        np.asarray(position),
        np.asarray(velocity),
        np.asarray(quaternion),
        np.asarray(body_rates),
    )


class ManualRotorController:
    """``ManualController`` behind the ``RotorController`` plug-in contract.

    Built-in default controller (``algorithms.controller`` ""), constructed
    from the context's nominal vehicle and the ``controller`` gain section.
    ``wrap`` adapts an existing ManualController instance.
    """

    def __init__(
        self, context: AlgorithmContext, options: Mapping[str, Any] | None = None
    ) -> None:
        self.inner = ManualController(
            context.vehicle, dict(options) if options else None
        )

    @classmethod
    def wrap(cls, controller: ManualController) -> "ManualRotorController":
        adapter = cls.__new__(cls)
        adapter.inner = controller
        return adapter

    @property
    def saturated(self) -> bool:
        return self.inner.saturated

    @property
    def setpoint_m(self) -> NDArray[np.float64] | None:
        return self.inner.target

    @property
    def yaw(self) -> float:
        return self.inner.yaw

    @property
    def landing(self) -> bool:
        return self.inner.landing

    def update_position(
        self,
        state: ControlState,
        request: FlightCommand | ReferencePoint,
        dt_s: float,
    ) -> None:
        args = (state.position_m, state.velocity_world_mps, state.quaternion_xyzw)
        if isinstance(request, ReferencePoint):
            self.inner.update_position_reference(*args, request)
        else:
            self.inner.update_position(*args, request, dt_s)

    def update_attitude(self, state: ControlState) -> NDArray[np.float64]:
        return self.inner.update_attitude(state.quaternion_xyzw, state.body_rates_rad_s)

    def allow_landing(self) -> None:
        self.inner.allow_landing()
