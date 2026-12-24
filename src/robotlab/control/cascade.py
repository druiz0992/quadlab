"""A drone controller made of three replaceable parts.

::

    request, state → PositionLoop → AttitudeSetpoint
                     AttitudeLoop → Wrench
                     Mixer        → thrust of each rotor

- **Position loop:** where should I be? It wants an acceleration, and so a
  tilt and a total thrust.
- **Attitude loop:** how should I be tilted? It asks for a turning force.
- **Mixer:** which rotor gives how much? It respects the rotors' limits.

Replace one part and keep the others with ``algorithms.controller:
"cascaded"``::

    "controller_options": {"position_loop": "mypkg.control:MyPositionLoop",
                           "position_loop_options": {"gain": 1.5}}

A part is a class built as ``cls(context, options)``. Parts you don't name are
the built-in ones (manual_loops.py) with the gains of the ``controller``
section.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..core.algorithms import AlgorithmContext
from ..core.loading import load_object
from .interface import ControlState
from .references import ReferencePoint
from .requests import FlightCommand


@dataclass(frozen=True)
class AttitudeSetpoint:
    """What the position loop wants, held until its next update.

    ``specific_force_mps2`` is the wanted acceleration plus 9.81 m/s² upwards
    (world axes): its direction is where the rotors should push, and its
    length times the mass is the thrust. ``rotation`` is the wanted attitude
    (3×3, body to world), and ``yaw_rate_rad_s`` the wanted turning speed
    around the vertical.
    """

    specific_force_mps2: NDArray[np.float64]
    rotation: NDArray[np.float64]
    yaw_rate_rad_s: float = 0.0


@dataclass(frozen=True)
class Wrench:
    """Total thrust along body z (N) and torque in body axes (N·m)."""

    thrust_n: float
    torque_nm: NDArray[np.float64]


@runtime_checkable
class PositionLoop(Protocol):
    """Runs at ``control.position_rate_hz``."""

    @property
    def setpoint_m(self) -> NDArray[np.float64] | None:
        """Where the drone should be (m, world), or None before the start."""

    def update(
        self,
        state: ControlState,
        request: FlightCommand | ReferencePoint,
        dt_s: float,
    ) -> AttitudeSetpoint:
        """``dt_s`` is the time since the previous update."""

    def allow_landing(self) -> None:
        """From now on, the drone may descend to the ground."""


@runtime_checkable
class AttitudeLoop(Protocol):
    """Runs at ``control.control_rate_hz``."""

    def update(
        self, state: ControlState, setpoint: AttitudeSetpoint, dt_s: float
    ) -> Wrench:
        """``dt_s`` is the time between this state and the previous one (0 the
        first time)."""


@runtime_checkable
class Mixer(Protocol):
    """Splits a wrench over the rotors."""

    def mix(self, wrench: Wrench) -> tuple[NDArray[np.float64], bool]:
        """Thrust of every rotor (N), and whether a limit was reached."""


BUILTIN_PARTS = {
    "position_loop": "robotlab.control.manual_loops:ManualPositionLoop",
    "attitude_loop": "robotlab.control.manual_loops:ManualAttitudeLoop",
    "mixer": "robotlab.control.manual_loops:LeastSquaresMixer",
}
PART_CONTRACTS: dict[str, Any] = {
    "position_loop": PositionLoop,
    "attitude_loop": AttitudeLoop,
    "mixer": Mixer,
}


class CascadedController:
    """The three parts behind the ``RotorController`` contract (module docs).

    ``options`` may name each part and give it ``<part>_options``. ``gains``
    are the options of the built-in parts. Raises ValueError for unknown
    options, or a class that does not follow its part's contract.
    """

    def __init__(self, context: AlgorithmContext, options: Mapping[str, Any]) -> None:
        known = {*BUILTIN_PARTS, *(f"{part}_options" for part in BUILTIN_PARTS)}
        unknown = set(options) - known - {"gains"}
        if unknown:
            raise ValueError(f"cascaded controller: unknown options {sorted(unknown)}")
        self.position_loop: PositionLoop = _build("position_loop", context, options)
        self.attitude_loop: AttitudeLoop = _build("attitude_loop", context, options)
        self.mixer: Mixer = _build("mixer", context, options)
        self.saturated = False
        self._setpoint: AttitudeSetpoint | None = None
        self._last_ns: int | None = None

    @property
    def setpoint_m(self) -> NDArray[np.float64] | None:
        return self.position_loop.setpoint_m

    def update_position(
        self,
        state: ControlState,
        request: FlightCommand | ReferencePoint,
        dt_s: float,
    ) -> None:
        self._setpoint = self.position_loop.update(state, request, dt_s)

    def update_attitude(self, state: ControlState) -> NDArray[np.float64]:
        if self._setpoint is None:
            raise RuntimeError("update_position must run before update_attitude")
        last = self._last_ns
        dt_s = 0.0 if last is None else (state.sim_time_ns - last) * 1e-9
        self._last_ns = state.sim_time_ns
        wrench = self.attitude_loop.update(state, self._setpoint, dt_s)
        thrusts, self.saturated = self.mixer.mix(wrench)
        return thrusts

    def allow_landing(self) -> None:
        self.position_loop.allow_landing()

    def summary(self) -> dict[str, Any]:
        """The parts' names, and their own ``summary()`` where they have one."""
        parts = {name: getattr(self, name) for name in BUILTIN_PARTS}
        return {
            name: dict(
                part=type(part).__name__,
                summary=part.summary() if hasattr(part, "summary") else None,
            )
            for name, part in parts.items()
        }


def _build(name: str, context: AlgorithmContext, options: Mapping[str, Any]) -> Any:
    """One part, from ``options`` or the built-in one."""
    spec = options.get(name)
    part_options = options.get(f"{name}_options")
    if not spec:
        # Own options replace single gains of the built-in part.
        spec = BUILTIN_PARTS[name]
        part_options = {**options.get("gains", {}), **(part_options or {})}
    part = load_object(spec)(context, part_options or {})
    contract = PART_CONTRACTS[name]
    if not isinstance(part, contract):
        raise ValueError(f"{spec} does not implement {contract.__name__}")
    return part
