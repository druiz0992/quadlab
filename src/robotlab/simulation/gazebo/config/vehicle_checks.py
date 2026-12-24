"""Checks of the drone body, rotors, and payload, and its properties.

Units are SI. Each function raises ValueError at the first problem.
"""

import math

from ....core.vehicle import DroneProperties
from .derived import rotor_layout
from .primitives import Settings

GRAVITY_MPS2 = 9.81


def check_motor_efficiency(data: Settings) -> None:
    """The figure of merit (rotor efficiency) is at most 1."""
    if data["motors"]["forward_figure_of_merit"] > 1:
        raise ValueError("motors.forward_figure_of_merit must be in (0, 1]")


def check_center_of_mass(data: Settings) -> None:
    """The centre of mass stays near the middle of the rotors."""
    vehicle = data["vehicle"]
    offset_m = max(abs(x) for x in vehicle["center_of_mass_offset_m"])
    if offset_m > vehicle["arm_offset_m"] / 2:
        raise ValueError("center_of_mass_offset_m must stay within half the arm offset")


def check_inertia(data: Settings) -> None:
    """No moment of inertia is larger than the other two together.

    No real body can break this rule. For example, (1, 1, 3) is impossible.
    """
    inertia = data["vehicle"]["body_inertia_kg_m2"]
    if 2 * max(inertia) > sum(inertia) + 1e-12:
        raise ValueError("Body inertia violates principal-moment triangle inequalities")


def check_rotors(data: Settings) -> None:
    """At least four lift rotors, and motor settings that match their count."""
    motors = data["motors"]
    rotors, _, axes = rotor_layout(data["vehicle"])
    count = len(rotors)
    for key in ("rotor_thrust_scale", "rotor_moment_scale"):
        if motors[key] and len(motors[key]) != count:
            raise ValueError(f"motors.{key} needs one value per rotor ({count}) or []")
    if sum(1 for axis in axes if axis[2] > 0.99) < 4:
        raise ValueError("vehicle needs at least four vertical (lift) rotors")
    for event in motors["faults"]["events"]:
        if event["rotor"] >= count:
            raise ValueError(f"motor fault rotor index must be below {count}")


def drone_properties(data: Settings) -> DroneProperties:
    """Build the vehicle properties from the settings.

    Raises ValueError if a value is too large to compute with, or if the
    thrust limit is more than the motors can give at full speed.
    """
    vehicle, motors = data["vehicle"], data["motors"]
    rotors, positions, axes = rotor_layout(vehicle)
    custom_layout = bool(vehicle["rotors"])
    properties = DroneProperties(
        body_mass=vehicle["body_mass_kg"],
        rotor_mass=vehicle["rotor_mass_kg"],
        body_inertia=tuple(vehicle["body_inertia_kg_m2"]),
        rotor_inertia=vehicle["rotor_inertia_kg_m2"],
        rotors=rotors,
        rotor_positions=positions if custom_layout else None,
        rotor_axes=axes if custom_layout else None,
        thrust_coefficient=motors["thrust_coefficient_n_s2"],
        moment_ratio=motors["reaction_moment_ratio_m"],
        rotor_drag_coefficient=motors["rotor_drag_coefficient"],
        rolling_moment_coefficient=motors["rolling_moment_coefficient"],
        max_rotor_speed=motors["max_speed_rad_s"],
        thrust_limit_n=motors["max_thrust_n"],
        rotor_height=vehicle["rotor_height_m"],
        propeller_diameter=vehicle["propeller_diameter_m"],
    )
    _check_numerical_limits(properties)
    return properties


def _check_numerical_limits(properties: DroneProperties) -> None:
    """Finite thrust and weight; thrust limit within the motors' ability."""
    try:
        physical_max_n = properties.thrust_coefficient * properties.max_rotor_speed**2
    except OverflowError as error:
        raise ValueError("Motor parameters overflow numerical limits") from error
    if not math.isfinite(physical_max_n) or not math.isfinite(
        properties.mass * GRAVITY_MPS2
    ):
        raise ValueError("Vehicle parameters overflow numerical limits")
    limit_n = properties.thrust_limit_n
    if limit_n is not None and limit_n > physical_max_n + 1e-12:
        raise ValueError("max_thrust_n exceeds motor speed/coefficient capability")


def check_payload(data: Settings) -> None:
    """The payload hangs below the body, on a cable or fixed to it."""
    payload = data["payload"]
    if not payload["enabled"]:
        return
    body_bottom_m = -data["vehicle"]["body_size_m"][2] / 2
    if payload["tether"]["enabled"]:
        _check_tether(data, body_bottom_m)
    elif payload["offset_m"][2] + payload["size_m"][2] / 2 > body_bottom_m:
        raise ValueError(
            "payload must hang below the body (offset_m z + size/2 below it)"
        )


def _check_tether(data: Settings, body_bottom_m: float) -> None:
    """Cable length, where it is attached, and a start in the air."""
    if data["simulation"]["start_on_ground"]:
        raise ValueError("A tethered payload needs an airborne start (rigid cable)")
    tether = data["payload"]["tether"]
    lengths = [tether["initial_length_m"]] + [
        event["length_m"] for event in tether["length_schedule"]
    ]
    if max(lengths) > tether["max_length_m"] or min(lengths) < 0.1:
        raise ValueError("tether lengths must be between 0.1 m and max_length_m")
    if tether["anchor_m"][2] > body_bottom_m:
        raise ValueError("tether anchor must be below the body")


def check_hover_thrust(data: Settings, properties: DroneProperties) -> None:
    """The lift rotors can carry the drone and its payload."""
    payload = data["payload"]
    carried_kg = payload["mass_kg"] if payload["enabled"] else 0.0
    weight_n = (properties.mass + carried_kg) * GRAVITY_MPS2
    if weight_n >= len(properties.lift_rotors) * properties.max_rotor_thrust:
        raise ValueError(
            "Insufficient thrust for hover; increase limits or reduce mass"
        )
