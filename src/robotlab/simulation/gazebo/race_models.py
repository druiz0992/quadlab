"""Gates and opponent drones of a drone race, as Gazebo models."""

from collections.abc import Sequence
from typing import Any
import xml.etree.ElementTree as ET

from ...core.gates import Gate, GateCourse
from .sdf import add_inertial, box, box_inertia, element, joined, plugin, pose_text

# Prefix of every gate's model name; other models must not use it.
GATE_PREFIX = "race_gate_"
GATE_COLOR = ".95 .45 .05 1"
FINISH_COLOR = ".95 .95 .95 1"
FRAME_M = 0.3
# An opponent: a bit larger than a real racer, so you can see it.
OPPONENT_SIZE_M = (0.4, 0.4, 0.1)
# Heavy, because its velocity is commanded: it pushes, and is hardly pushed.
OPPONENT_MASS_KG = 1000.0
OPPONENT_ODOMETRY_TOPIC = "/robotlab/opponents/{name}/odometry"
OPPONENT_COMMAND_TOPIC = "/robotlab/opponents/{name}/cmd_vel"


def add_gates(world: ET.Element, course: GateCourse) -> None:
    """Every gate of the course; the last one, the finish, is white."""
    for number, gate in enumerate(course.gates, start=1):
        color = FINISH_COLOR if number == len(course.gates) else GATE_COLOR
        _add_gate(world, f"{GATE_PREFIX}{number}", gate, color)


def _add_gate(world: ET.Element, name: str, gate: Gate, color: str) -> None:
    """Two posts and a top; also a sill if the opening is above the ground."""
    x, y, z = gate.position_m
    yaw_rad = gate.yaw_deg * 3.141592653589793 / 180
    model = element(world, "model", name=name)
    element(model, "static", "true")
    element(model, "pose", pose_text((x, y, 0, 0, 0, yaw_rad)))
    link = element(model, "link", name="link")
    bottom, top = z - gate.height_m / 2, z + gate.height_m / 2
    side = (gate.width_m + FRAME_M) / 2
    post = [FRAME_M, FRAME_M, top + FRAME_M]
    beam = [FRAME_M, gate.width_m, FRAME_M]
    parts = [("left", post, side, post[2] / 2), ("right", post, -side, post[2] / 2)]
    parts.append(("top", beam, 0.0, top + FRAME_M / 2))
    if bottom > FRAME_M:
        parts.append(("sill", beam, 0.0, bottom - FRAME_M / 2))
    for part, size, offset, height in parts:
        box(link, part, size, color, pose_text((0, offset, height, 0, 0, 0)))


def add_race_opponents(
    world: ET.Element,
    course: GateCourse,
    opponents: Sequence[dict[str, Any]],
    rate_hz: float,
) -> None:
    """The opponents on their start positions, facing the first gate.

    Raises ValueError if the scene has too few start positions."""
    if len(opponents) > len(course.grid_m):
        raise ValueError(
            f"The scene has {len(course.grid_m)} start positions for opponents "
            f"(race.grid_m), but {len(opponents)} are configured"
        )
    yaw_rad = course.gates[0].yaw_deg * 3.141592653589793 / 180
    for opponent, position in zip(opponents, course.grid_m):
        name = opponent["name"]
        model = element(world, "model", name=name)
        element(model, "pose", pose_text((*position, 0, 0, yaw_rad)))
        link = element(model, "link", name="base_link")
        element(link, "gravity", "false")
        inertia = box_inertia(OPPONENT_MASS_KG, OPPONENT_SIZE_M)
        add_inertial(link, OPPONENT_MASS_KG, inertia)
        _add_opponent_shape(link, joined([*opponent["color"], 1]))
        velocity = plugin(model, "velocity-control", "VelocityControl")
        element(velocity, "topic", OPPONENT_COMMAND_TOPIC.format(name=name))
        odometry = plugin(model, "odometry-publisher", "OdometryPublisher")
        element(odometry, "dimensions", 3)
        element(odometry, "odom_publish_frequency", rate_hz)
        element(odometry, "odom_topic", OPPONENT_ODOMETRY_TOPIC.format(name=name))


def _add_opponent_shape(link: ET.Element, color: str) -> None:
    """A coloured body, two dark arms, and a light nose that shows the front."""
    length, width, height = OPPONENT_SIZE_M
    box(link, "body", [length / 2, width / 2, height], color)
    dark, light = ".1 .1 .1 1", ".95 .95 .95 1"
    box(link, "arm_x", [length, 0.05, 0.03], dark, collision=False)
    box(link, "arm_y", [0.05, width, 0.03], dark, collision=False)
    nose = pose_text((length / 2, 0, 0.03, 0, 0, 0))
    box(link, "nose", [0.06, 0.06, 0.06], light, nose, collision=False)
