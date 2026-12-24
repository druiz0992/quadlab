"""The equations of motion of a car on flat ground: the "bicycle" model.

The left and right wheels are combined into one front and one rear wheel.

States: ``position`` (m, world x and y), ``yaw`` (rad, 0 along world x),
``velocity_body`` (m/s: forward, left), ``yaw_rate`` (rad/s, + is left).
Inputs: ``steering`` (rad, the front wheels, + is left) and ``wheel_force``
(N, all tyres together along the car: + drives, − brakes).

- A tyre that is dragged sideways pushes back. How much depends on the slip
  angle and on the weight on the tyre: the Magic Formula (Pacejka, *Tire and
  Vehicle Dynamics*, 3rd ed., 2012, §4.3.2).
- Speeding up moves weight to the rear tyres, and braking to the front.
- A tyre that pushes hard forward or back has less grip left for the side
  (friction ellipse). The driven wheels drive; all wheels brake, each by the
  weight on it.
- Downforce and air drag grow with the speed squared.

``wheel_force`` becomes a motor torque per driven wheel as force × tyre
radius / number of driven wheels.

Left out, on purpose: hills, the bouncing and leaning of the body, slow
actuators, and surfaces other than asphalt. Below ``LOW_SPEED_MPS`` the slip
angle is only a rough guess. Only for cars that steer with the front wheels,
not for the tractor (all wheels) or the rover (none).
"""

from typing import Any

from ..core.algorithms import AlgorithmContext
from ..core.wheeled_vehicle import TyreParameters, WheeledProperties
from .model import DynamicsModel, require_casadi

# Added to the forward speed (root of squares) so that the slip angle stays
# defined at standstill.
LOW_SPEED_MPS = 1.0
# Between driving and braking the formulas change smoothly over this force,
# as a fraction of the weight.
SWITCH_FRACTION = 0.02
# Grip that always remains for the side, so that the root stays smooth.
MIN_SIDE_GRIP = 0.05


def car_model(context: AlgorithmContext) -> DynamicsModel:
    """The car in ``context`` as a ``DynamicsModel`` (module docs). Raises
    ValueError for a robot that does not steer with its front wheels only."""
    ca = require_casadi()
    vehicle = context.wheeled
    if vehicle is None or vehicle.steering_layout != "ackermann":
        raise ValueError(
            "car_model is for robots that steer with their front wheels only. "
            "Write your own model for this one (docs/12_dynamics.md)"
        )
    hub_x = vehicle.hub_positions_m()[:, 0]
    steered = vehicle.mask("steered")
    front_m, rear_m = float(hub_x[steered].mean()), float(-hub_x[~steered].mean())
    driven_front = float(steered[vehicle.mask("driven")].mean())
    lever = _height_m(vehicle) / (front_m + rear_m)
    weight_n = vehicle.mass_kg * context.gravity_mps2
    static_front_n = weight_n * rear_m / (front_m + rear_m)
    aero = vehicle.aero
    pressure = 0.5 * aero.air_density_kg_m3

    def formula(x: Any, u: Any) -> dict[str, Any]:
        forward, left = x.velocity_body[0], x.velocity_body[1]
        down = pressure * aero.downforce_area_m2 * forward**2
        front_load = (
            static_front_n
            + aero.downforce_front_fraction * down
            - lever * u.wheel_force
        )
        rear_load = weight_n + down - front_load
        driving = (1 + ca.tanh(u.wheel_force / (SWITCH_FRACTION * weight_n))) / 2
        front_share = driving * driven_front + (1 - driving) * front_load / (
            weight_n + down
        )
        front_n = _side_force(
            vehicle.tyre, front_load, forward, left + front_m * x.yaw_rate, u.steering
        ) * _side_grip(vehicle.tyre, front_load, front_share * u.wheel_force)
        rear_n = _side_force(
            vehicle.tyre, rear_load, forward, left - rear_m * x.yaw_rate, 0.0
        ) * _side_grip(vehicle.tyre, rear_load, (1 - front_share) * u.wheel_force)
        drag = pressure * aero.drag_area_m2 * ca.sqrt(forward**2 + left**2 + 1e-6)
        ahead = u.wheel_force - front_n * ca.sin(u.steering) - drag * forward
        sideways = front_n * ca.cos(u.steering) + rear_n - drag * left
        turning = front_m * front_n * ca.cos(u.steering) - rear_m * rear_n
        c, s = ca.cos(x.yaw), ca.sin(x.yaw)
        return {
            "position": [c * forward - s * left, s * forward + c * left],
            "yaw": x.yaw_rate,
            # The axes turn with the car, hence the yaw-rate terms.
            "velocity_body": [
                ahead / vehicle.mass_kg + x.yaw_rate * left,
                sideways / vehicle.mass_kg - x.yaw_rate * forward,
            ],
            "yaw_rate": turning / vehicle.inertia_kg_m2[2],
        }

    return DynamicsModel(
        {"position": 2, "yaw": 1, "velocity_body": 2, "yaw_rate": 1},
        {"steering": 1, "wheel_force": 1},
        formula,
    )


def _height_m(vehicle: WheeledProperties) -> float:
    """Height of the centre of mass above flat ground, with the springs
    pressed in by the car's weight."""
    hub_z = float(vehicle.hub_positions_m()[:, 2].mean()) + vehicle.ride_drop_m
    return vehicle.tyre.radius_m - hub_z


def _side_grip(tyre: TyreParameters, load_n: Any, along_n: Any) -> Any:
    """Part of the sideways grip (0..1) that is left when the tyres already
    push with ``along_n`` along the car."""
    ca = require_casadi()
    used = along_n / (tyre.friction_longitudinal * load_n)
    return ca.sqrt(ca.fmax(1 - used**2, MIN_SIDE_GRIP**2))


def _side_force(
    tyre: TyreParameters, load_n: Any, forward: Any, left: Any, steering: Any
) -> Any:
    """Force to the wheel's left (N) for the velocity of its contact point
    (body axes, m/s)."""
    ca = require_casadi()
    along = forward * ca.cos(steering) + left * ca.sin(steering)
    across = left * ca.cos(steering) - forward * ca.sin(steering)
    slip = -across / ca.sqrt(along**2 + LOW_SPEED_MPS**2)
    curve = tyre.lateral
    bent = curve.stiffness_b * slip
    bent -= curve.curvature_e * (bent - ca.atan(bent))
    return tyre.friction_lateral * load_n * ca.sin(curve.shape_c * ca.atan(bent))
