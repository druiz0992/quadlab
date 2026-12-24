"""The equations of motion of a drone, as an example to copy and extend.

States: ``position`` (m, world), ``velocity`` (m/s, world), ``attitude``
(xyzw, body to world), ``body_rates`` (rad/s, body). Input: ``rotor_thrust``
(N per rotor).

- Newton: acceleration = rotated thrust / mass − gravity.
- Euler: J ω_dot = torque − ω × (J ω).
- Rotor drag: a propeller that moves sideways is pushed back. The rotors sit
  above the body, so this push also tilts the drone. Without it the model
  misses most of the tilting in forward flight.

The rotor speed in the drag is the hover speed, so that the formulas stay
smooth. Left out, on purpose: motor delay (20 to 30 ms by default), body drag,
wind, ground effect, battery, and payload. ``robotlab-check-model`` shows how much
that costs. Mass and geometry are the drone as designed, from the settings.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..core.algorithms import AlgorithmContext
from ..core.vehicle import DroneProperties
from .model import DynamicsModel, require_casadi
from .rotation import quaternion_rate, rotate, rotate_back


def multirotor_model(context: AlgorithmContext) -> DynamicsModel:
    """The drone in ``context`` as a ``DynamicsModel`` (module docs)."""
    ca = require_casadi()
    vehicle = context.vehicle
    mass_kg = vehicle.mass
    inertia = ca.DM(np.diag(total_inertia_kg_m2(vehicle)))
    axes = ca.DM(np.asarray(vehicle.axes, float).T)
    torque_per_newton = ca.DM(rotor_torque_m(vehicle))
    gravity = ca.DM([0, 0, -context.gravity_mps2])

    def formula(x: Any, u: Any) -> dict[str, Any]:
        velocity_body = rotate_back(x.attitude, x.velocity)
        drag_force, drag_torque = _rotor_drag(vehicle, velocity_body, x.body_rates)
        force_body = axes @ u.rotor_thrust + drag_force
        torque_body = torque_per_newton @ u.rotor_thrust + drag_torque
        spin = inertia @ x.body_rates
        return {
            "position": x.velocity,
            "velocity": rotate(x.attitude, force_body) / mass_kg + gravity,
            "attitude": quaternion_rate(x.attitude, x.body_rates),
            "body_rates": (torque_body - ca.cross(x.body_rates, spin))
            / ca.diag(inertia),
        }

    return DynamicsModel(
        {"position": 3, "velocity": 3, "attitude": 4, "body_rates": 3},
        {"rotor_thrust": len(vehicle.rotors)},
        formula,
        quaternions=("attitude",),
    )


def _rotor_drag(
    vehicle: DroneProperties, velocity_body: Any, body_rates: Any
) -> tuple[Any, Any]:
    """Drag force (N) and torque (N m) of the lift rotors in still air, in
    body axes. Rotors that point forward are ignored."""
    ca = require_casadi()
    lift = vehicle.lift_rotors
    if not lift:
        return ca.SX.zeros(3), ca.SX.zeros(3)
    hover_n = vehicle.mass * 9.81 / len(lift)
    speed_rad_s = float(np.sqrt(hover_n / vehicle.thrust_coefficient))
    force, torque = ca.SX.zeros(3), ca.SX.zeros(3)
    for index in lift:
        position = ca.DM(vehicle.positions[index])
        axis = ca.DM(vehicle.axes[index])
        moving = velocity_body + ca.cross(body_rates, position)
        sideways = moving - ca.dot(moving, axis) * axis
        push = -vehicle.rotor_drag_coefficient * speed_rad_s * sideways
        force += push
        torque += ca.cross(position, push)
        torque -= vehicle.rolling_moment_coefficient * speed_rad_s * sideways
    return force, torque


def rotor_torque_m(vehicle: DroneProperties) -> NDArray[np.float64]:
    """Body torque per newton of each rotor (3 × rotors), in metres.

    Lever arm × thrust axis, plus the propeller's drag torque, which turns the
    drone against the propeller's own direction.
    """
    positions = np.asarray(vehicle.positions, float)
    axes = np.asarray(vehicle.axes, float)
    spin = np.array([rotor[2] for rotor in vehicle.rotors], float)
    lever = np.cross(positions, axes)
    return (lever - vehicle.moment_ratio * spin[:, None] * axes).T


def total_inertia_kg_m2(vehicle: DroneProperties) -> NDArray[np.float64]:
    """Principal inertias of the body plus the rotors as point masses.

    About the body origin; the rotors move the centre of mass by only a few
    millimetres, which is ignored.
    """
    x, y, z = np.asarray(vehicle.positions, float).T
    rotors = vehicle.rotor_mass * np.array(
        [np.sum(y**2 + z**2), np.sum(x**2 + z**2), np.sum(x**2 + y**2)]
    )
    own = len(vehicle.rotors) * vehicle.rotor_inertia
    return np.asarray(vehicle.body_inertia, float) + rotors + own
