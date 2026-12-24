"""SDF model of the drone: body, rotors, motors, and native controller.

``build_drone`` lists the parts. Sensors are in ``body_sensors.py`` and the
payload is in ``payload_model.py``.
"""

import math
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import ArrayLike

from ...core.vehicle import DroneProperties
from ..terrain import Terrain
from .body_sensors import add_body_sensors
from .config import (
    DroneConfig,
    load_drone_config,
    rotor_scale,
    wind_effects_enabled,
)
from .payload_model import add_payload_mount
from .sdf import add_inertial, box, element, fill, joined, plugin

# Gazebo's motor model spins rotor joints at speed / slowdown (visual only).
ROTOR_VELOCITY_SLOWDOWN = 10
ROTOR_STATE_TOPIC = "/robotlab/rotor_state"
WING_COLOR = ".85 .85 .9 1"


def build_drone(
    world: ET.Element,
    render_sensors: bool = False,
    control_mode: str = "velocity",
    config: DroneConfig | None = None,
    terrain: Terrain | None = None,
) -> ET.Element:
    """Add the drone to ``world`` and return its model.

    ``control_mode`` ``velocity`` adds Gazebo's own flight controller; in
    ``rotor-thrust`` Python commands the motors. Raises ValueError for another
    mode, or for velocity mode with tilted or forward-facing rotors.
    """
    if control_mode not in {"velocity", "rotor-thrust"}:
        raise ValueError("Unknown control mode")
    config = config or load_drone_config(render_sensors=render_sensors)
    settings, properties = config.data, config.properties
    drone = element(world, "model", name="drone")
    element(drone, "pose", joined(spawn_position(settings, terrain)) + " 0 0 0")
    _add_body(drone, settings, properties)
    if control_mode == "velocity":
        _add_velocity_controller(drone, settings["velocity_controller"], properties)
    _add_rotors(drone, settings["motors"], properties)
    if settings["payload"]["enabled"]:
        add_payload_mount(drone, settings["payload"])
    if settings["motors"]["esc"]["telemetry"]["enabled"]:
        _add_rotor_telemetry(drone, len(properties.rotors))
    add_odometry(drone, settings["control"]["odometry_rate_hz"], "/robotlab/odometry")
    return drone


def add_odometry(model: ET.Element, rate_hz: float, topic: str) -> None:
    """Publishes the true pose and velocity of ``model`` on ``topic``."""
    odometry = plugin(model, "odometry-publisher", "OdometryPublisher")
    fill(odometry, dict(dimensions=3, odom_publish_frequency=rate_hz, odom_topic=topic))


# Body -----------------------------------------------------------------------


def _add_body(
    drone: ET.Element, settings: dict[str, Any], properties: DroneProperties
) -> None:
    """The body link: mass, box, wing, and sensors."""
    base = element(drone, "link", name="base_link")
    if wind_effects_enabled(settings["wind"]):
        element(base, "enable_wind", "true")
    # Mass centre away from the body origin (odometry stays at the origin).
    centre = settings["vehicle"]["center_of_mass_offset_m"]
    add_inertial(
        base,
        properties.body_mass,
        properties.body_inertia,
        centre if any(centre) else None,
    )
    size = settings["vehicle"]["body_size_m"]
    box(base, "body", size, ".15 .3 .7 1")
    # Heading marker: a red stripe on top of the body's front half, scaled to
    # the body so it never sits in front of a forward-mounted camera.
    bx, by, bz = size
    box(
        base,
        "nose",
        [bx / 2, by / 8, 0.01],
        ".9 .1 .1 1",
        f"{bx / 4} 0 {bz / 2 + 0.005} 0 0 0",
        collision=False,
    )
    if settings["fixed_wing"]["enabled"]:
        _add_wing(base, settings["fixed_wing"], tail_x=-0.45 * bx)
    add_body_sensors(base, settings["sensors"])


def _add_wing(base: ET.Element, wing: dict[str, Any], tail_x: float) -> None:
    """Wing, tail, and fin. Visual only: the aerodynamics are computed in
    Python, and contacts use the fuselage box."""
    chord, span = wing["chord_m"], wing["wingspan_m"]
    for name, size, pose in (
        ("wing", [chord, span, 0.03], "0 0 0 0 0 0"),
        ("tail", [0.6 * chord, 0.3 * span, 0.02], f"{tail_x} 0 0.05 0 0 0"),
        ("fin", [0.6 * chord, 0.02, 0.3], f"{tail_x} 0 0.2 0 0 0"),
    ):
        box(base, name, size, WING_COLOR, pose, collision=False)


# Rotors and motors ----------------------------------------------------------


def _add_velocity_controller(
    drone: ET.Element, gains: dict[str, Any], properties: DroneProperties
) -> None:
    """Gazebo's flight controller, which follows velocity commands."""
    if len(properties.lift_rotors) != len(properties.rotors):
        raise ValueError("Velocity mode needs every rotor vertical; use rotor-thrust")
    control = plugin(drone, "multicopter-control", "MulticopterVelocityControl")
    fill(
        control,
        dict(
            robotNamespace="drone",
            commandSubTopic="cmd_vel",
            enableSubTopic="enable",
            comLinkName="base_link",
            velocityGain=joined(gains["velocity_gain"]),
            attitudeGain=joined(gains["attitude_gain"]),
            angularRateGain=joined(gains["angular_rate_gain"]),
            maximumLinearAcceleration=joined(gains["max_acceleration_mps2"]),
        ),
    )
    rotors = element(control, "rotorConfiguration")
    for index, (_, _, direction) in enumerate(properties.rotors):
        fill(
            element(rotors, "rotor"),
            dict(
                jointName=f"rotor_{index}_joint",
                forceConstant=properties.thrust_coefficient,
                momentConstant=properties.moment_ratio,
                direction=direction,
            ),
        )


def _add_rotors(
    drone: ET.Element, motors: dict[str, Any], properties: DroneProperties
) -> None:
    """Every rotor with its motor."""
    count = len(properties.rotors)
    # True per-rotor constants (manufacturing spread, randomization).
    thrust_scale = rotor_scale(motors, "rotor_thrust_scale", count)
    moment_scale = rotor_scale(motors, "rotor_moment_scale", count)
    for index in range(count):
        _add_rotor_link(drone, index, properties)
        _add_motor(
            drone,
            index,
            motors,
            properties,
            thrust_coefficient=properties.thrust_coefficient * thrust_scale[index],
            moment_ratio=properties.moment_ratio * moment_scale[index],
        )


def _add_rotor_link(drone: ET.Element, index: int, properties: DroneProperties) -> None:
    """A propeller blade and the joint it spins on."""
    name = f"rotor_{index}"
    link = element(drone, "link", name=name)
    # The motor model pushes along the rotor link's +z (checked in Gazebo),
    # so the link is rotated to point +z along the thrust axis.
    rotation = _axis_rpy(properties.axes[index])
    element(link, "pose", joined((*properties.positions[index], *rotation)))
    add_inertial(link, properties.rotor_mass, [properties.rotor_inertia] * 3)
    diameter = properties.propeller_diameter
    box(link, "blade", [diameter, diameter / 10, 0.01], ".1 .1 .1 1", collision=False)
    joint = element(drone, "joint", name=name + "_joint", type="revolute")
    fill(joint, dict(parent="base_link", child=name))
    element(element(joint, "axis"), "xyz", "0 0 1")


def _add_motor(
    drone: ET.Element,
    index: int,
    motors: dict[str, Any],
    properties: DroneProperties,
    *,
    thrust_coefficient: float,
    moment_ratio: float,
) -> None:
    """Gazebo's motor model: turns a speed command (rad/s) into thrust."""
    name, direction = f"rotor_{index}", properties.rotors[index][2]
    motor = plugin(drone, "multicopter-motor-model", "MulticopterMotorModel")
    top_speed = (properties.max_rotor_thrust / properties.thrust_coefficient) ** 0.5
    fill(
        motor,
        dict(
            robotNamespace="drone",
            jointName=name + "_joint",
            linkName=name,
            turningDirection="ccw" if direction == 1 else "cw",
            timeConstantUp=motors["time_constant_up_s"],
            timeConstantDown=motors["time_constant_down_s"],
            maxRotVelocity=top_speed,
            motorConstant=thrust_coefficient,
            momentConstant=moment_ratio,
            commandSubTopic="command/motor_speed",
            actuator_number=index,
            rotorDragCoefficient=motors["rotor_drag_coefficient"],
            rollingMomentCoefficient=motors["rolling_moment_coefficient"],
            rotorVelocitySlowdownSim=ROTOR_VELOCITY_SLOWDOWN,
            motorType="velocity",
        ),
    )


def _add_rotor_telemetry(drone: ET.Element, rotor_count: int) -> None:
    """Rotor joint velocities (actual speed / slowdown) for ESC telemetry."""
    states = plugin(drone, "joint-state-publisher", "JointStatePublisher")
    element(states, "topic", ROTOR_STATE_TOPIC)
    for index in range(rotor_count):
        element(states, "joint_name", f"rotor_{index}_joint")


def _axis_rpy(axis: ArrayLike) -> tuple[float, float, float]:
    """Fixed-axis roll, pitch, yaw rotating +z onto the unit ``axis``.

    SDF poses are R = Rz(yaw)·Ry(pitch)·Rx(roll); with roll 0,
    Rz(ψ)·Ry(θ)·ẑ = (sinθ cosψ, sinθ sinψ, cosθ), so θ = acos(a_z) and
    ψ = atan2(a_y, a_x).
    """
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    pitch = math.acos(max(-1.0, min(1.0, z)))
    yaw = math.atan2(y, x) if pitch > 1e-12 else 0.0
    return 0.0, pitch, yaw


# Start position -------------------------------------------------------------


def spawn_position(
    settings: dict[str, Any], terrain: Terrain | None = None
) -> list[float]:
    """Configured spawn, or resting on the ground (body box bottom on terrain).

    A 2 mm clearance avoids starting interpenetrated with the ground. With
    terrain, the ground height at the spawn x, y is used.
    """
    x, y, z = settings["simulation"]["spawn_position_m"]
    if settings["simulation"]["start_on_ground"]:
        ground = 0.0 if terrain is None else float(terrain.height(x, y))
        z = ground + settings["vehicle"]["body_size_m"][2] / 2 + 0.002
        payload = settings["payload"]
        if payload["enabled"]:
            # Stand on the payload when it hangs below the body.
            z = max(
                z, ground + payload["size_m"][2] / 2 - payload["offset_m"][2] + 0.002
            )
    return [x, y, z]
