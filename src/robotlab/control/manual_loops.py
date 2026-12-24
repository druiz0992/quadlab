"""The built-in position loop, attitude loop, and mixer (cascade.py).

``ManualController`` (manual.py) uses them too, so both fly the same.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from ..core.algorithms import AlgorithmContext
from .cascade import AttitudeSetpoint, Wrench
from .interface import ControlState
from .references import ReferencePoint
from .requests import FlightCommand

DEFAULT_GAINS: dict[str, Any] = dict(
    position_gain=1.2,
    velocity_gain=2.2,
    attitude_gain=[1.8, 1.8, 0.8],
    angular_rate_gain=[0.35, 0.35, 0.25],
    max_acceleration_mps2=2.0,
    max_position_error_m=1.5,
    min_altitude_m=0.4,
)


class ManualPositionLoop:
    """Follows the pilot's sticks or a mission.

    acceleration = Kp · position error + Kv · speed error (+ the mission's own
    acceleration), limited to ``max_acceleration_mps2``. Sticks move a
    setpoint, which stays within ``max_position_error_m`` of the drone.
    """

    def __init__(self, context: AlgorithmContext, options: Any = None) -> None:
        self.settings: Mapping[str, Any] = options or DEFAULT_GAINS
        self.target: NDArray[np.float64] | None = None
        self.yaw = 0.0
        self.landing = False

    @property
    def setpoint_m(self) -> NDArray[np.float64] | None:
        return self.target

    def allow_landing(self) -> None:
        """Let descent continue below ``min_altitude_m`` (landing sequences)."""
        self.landing = True

    def update(
        self,
        state: ControlState,
        request: FlightCommand | ReferencePoint,
        dt_s: float,
    ) -> AttitudeSetpoint:
        """See ``PositionLoop``; pilot sticks need dt_s in (0, 0.1] s."""
        if isinstance(request, ReferencePoint):
            return self._follow_reference(state, request)
        return self._follow_sticks(state, request, dt_s)

    def _follow_sticks(
        self, state: ControlState, command: FlightCommand, dt: float
    ) -> AttitudeSetpoint:
        values = np.concatenate(
            (
                state.position_m,
                state.velocity_world_mps,
                state.quaternion_xyzw,
                [command.forward_mps, command.yaw_rate_rps, command.climb_mps, dt],
            )
        )
        if not np.isfinite(values).all() or not 0 < dt <= 0.1:
            raise ValueError(
                "Controller requires finite state/commands and dt in (0, 0.1]"
            )
        settings = self.settings
        position, velocity = map(
            np.asarray, (state.position_m, state.velocity_world_mps)
        )
        self._start(position, state.quaternion_xyzw)
        self.yaw = float(
            (self.yaw + command.yaw_rate_rps * dt + np.pi) % (2 * np.pi) - np.pi
        )
        desired_velocity = np.array(
            [
                command.forward_mps * np.cos(self.yaw),
                command.forward_mps * np.sin(self.yaw),
                command.climb_mps,
            ]
        )
        target = self._moved_target(position, desired_velocity * dt)
        # The minimum-altitude floor is lifted only for a landing sequence.
        if not self.landing:
            target[2] = max(settings["min_altitude_m"], target[2])
            if position[2] <= settings["min_altitude_m"] and desired_velocity[2] < 0:
                desired_velocity[2] = 0
        self.target = target
        acceleration = np.clip(
            settings["position_gain"] * (target - position)
            + settings["velocity_gain"] * (desired_velocity - velocity),
            -settings["max_acceleration_mps2"],
            settings["max_acceleration_mps2"],
        )
        return self.setpoint_for(acceleration, command.yaw_rate_rps)

    def _start(self, position: NDArray[np.float64], quaternion: Any) -> None:
        """Begin at the drone's own position and heading."""
        if self.target is None:
            R = Rotation.from_quat(quaternion).as_matrix()
            self.target = np.array(position, dtype=float)
            self.yaw = float(np.arctan2(R[1, 0], R[0, 0]))

    def _moved_target(
        self, position: NDArray[np.float64], step: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """The setpoint after ``step``, kept near the drone so that it does not
        run away while an obstacle blocks the drone."""
        assert self.target is not None  # _start ran
        limit = self.settings["max_position_error_m"]
        return position + np.clip(self.target + step - position, -limit, limit)

    def _follow_reference(
        self, state: ControlState, reference: ReferencePoint
    ) -> AttitudeSetpoint:
        """Same gains, plus the mission's acceleration as feed-forward:
        a = Kp (p_ref − p) + Kv (v_ref − v) + a_ref, limited as for sticks."""
        values = np.concatenate(
            (
                state.position_m,
                state.velocity_world_mps,
                state.quaternion_xyzw,
                reference.position_m,
                reference.velocity_mps,
                reference.acceleration_mps2,
                [reference.yaw_rad, reference.yaw_rate_rad_s],
            )
        )
        if not np.isfinite(values).all():
            raise ValueError("Controller requires finite state and reference")
        settings = self.settings
        position, velocity = map(
            np.asarray, (state.position_m, state.velocity_world_mps)
        )
        target = np.array(reference.position_m, float)
        if not self.landing:
            target[2] = max(settings["min_altitude_m"], target[2])
        limit = settings["max_position_error_m"]
        self.target = position + np.clip(target - position, -limit, limit)
        self.yaw = float(reference.yaw_rad)
        acceleration = np.clip(
            settings["position_gain"] * (self.target - position)
            + settings["velocity_gain"] * (reference.velocity_mps - velocity)
            + reference.acceleration_mps2,
            -settings["max_acceleration_mps2"],
            settings["max_acceleration_mps2"],
        )
        return self.setpoint_for(acceleration, reference.yaw_rate_rad_s)

    def setpoint_for(
        self, acceleration: NDArray[np.float64], yaw_rate_rad_s: float
    ) -> AttitudeSetpoint:
        """Force and attitude that give ``acceleration`` (world), nose along
        the wanted heading."""
        specific_force = acceleration + [0, 0, 9.81]
        z_axis = specific_force / np.linalg.norm(specific_force)
        heading = np.array([np.cos(self.yaw), np.sin(self.yaw), 0])
        y_axis = np.cross(z_axis, heading)
        y_axis /= np.linalg.norm(y_axis)
        rotation = np.column_stack((np.cross(y_axis, z_axis), y_axis, z_axis))
        return AttitudeSetpoint(specific_force, rotation, yaw_rate_rad_s)


class ManualAttitudeLoop:
    """Turning force from the tilt error and the turn rate error."""

    def __init__(self, context: AlgorithmContext, options: Any = None) -> None:
        self._mass_kg = context.vehicle.mass
        self.settings: Mapping[str, Any] = options or DEFAULT_GAINS

    def update(
        self, state: ControlState, setpoint: AttitudeSetpoint, dt_s: float
    ) -> Wrench:
        """See ``AttitudeLoop``. Attitude error: ½ (R_dᵀR − RᵀR_d)."""
        quaternion, body_rates = state.quaternion_xyzw, state.body_rates_rad_s
        if not np.isfinite(np.concatenate((quaternion, body_rates))).all():
            raise ValueError("Controller requires finite attitude and body rates")
        settings, desired_R = self.settings, setpoint.rotation
        rates = np.asarray(body_rates)
        R = Rotation.from_quat(quaternion).as_matrix()
        error_matrix = 0.5 * (desired_R.T @ R - R.T @ desired_R)
        error = np.array([error_matrix[2, 1], error_matrix[0, 2], error_matrix[1, 0]])
        desired_rates = R.T @ desired_R @ np.array([0, 0, setpoint.yaw_rate_rad_s])
        torque = -np.array(settings["attitude_gain"]) * error - np.array(
            settings["angular_rate_gain"]
        ) * (rates - desired_rates)
        thrust = max(0.0, self._mass_kg * np.dot(setpoint.specific_force_mps2, R[:, 2]))
        return Wrench(thrust, torque)


class LeastSquaresMixer:
    """Splits the wrench over the vertical (lift) rotors; others get zero.

    If a rotor would exceed its limits, it finds the closest possible wrench,
    in which roll and pitch count four times as much as thrust and yaw: losing
    height is better than tipping over.
    """

    def __init__(self, context: AlgorithmContext, options: Any = None) -> None:
        vehicle = context.vehicle
        self._maximum_n = vehicle.max_rotor_thrust
        self._lift = np.array(vehicle.lift_rotors)
        self._rotor_count = len(vehicle.rotors)
        x, y, directions = np.asarray(vehicle.rotors)[self._lift].T
        # Rows: thrust, roll, pitch, yaw. Gazebo's reaction torque opposes the
        # rotor's turning direction.
        self.allocation = np.array(
            [np.ones(len(x)), y, -x, -directions * vehicle.moment_ratio]
        )

    def mix(self, wrench: Wrench) -> tuple[NDArray[np.float64], bool]:
        """See ``Mixer``."""
        wanted = np.r_[wrench.thrust_n, wrench.torque_nm]
        # Minimum-norm solution: exact for four lift rotors, spreads load for more.
        forces = np.linalg.pinv(self.allocation) @ wanted
        maximum = self._maximum_n
        saturated = bool(np.any(forces < 0) or np.any(forces > maximum))
        if saturated:
            weights = np.array([1, 4, 4, 1])
            forces = lsq_linear(
                weights[:, None] * self.allocation,
                weights * wanted,
                bounds=(0, maximum),
            ).x
        thrusts = np.zeros(self._rotor_count)
        thrusts[self._lift] = np.clip(forces, 0, maximum)
        return thrusts, saturated
