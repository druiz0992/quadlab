"""The smallest useful model: a pendulum with a motor at its hinge.

``angle`` is 0 when it hangs down and π when it stands up (rad).
"""

from typing import Any

from ..model import DynamicsModel, require_casadi


def pendulum_model(
    mass_kg: float = 1.0, length_m: float = 0.5, friction_nm_s: float = 0.05
) -> DynamicsModel:
    """A point mass on a massless rod; the input is the motor torque (N m)."""
    ca = require_casadi()
    inertia = mass_kg * length_m**2

    def formula(x: Any, u: Any) -> dict[str, Any]:
        gravity_torque = -mass_kg * 9.81 * length_m * ca.sin(x.angle)
        torque = u.torque + gravity_torque - friction_nm_s * x.rate
        return {"angle": x.rate, "rate": torque / inertia}

    return DynamicsModel({"angle": 1, "rate": 1}, {"torque": 1}, formula)
