"""What a tractor pulls or carries at its hitch: a trailer or a plough.

Their wheel and soil forces are computed in Python
(``experiments/wheeled/trailer.py``, ``simulation/wheeled/implement.py``).
"""

import math
from typing import Any
import xml.etree.ElementTree as ET

from ...core.wheeled_vehicle import WheeledProperties
from .sdf import add_inertial, box, box_inertia, element, fill, plugin, pose_text
from .wheel_shapes import add_wheel_collision, add_wheel_visual

TRAILER_JOINT_TOPIC = "/robotlab/trailer/joint_state"
TRAILER_COLOR = ".55 .4 .2 1"
IMPLEMENT_LIFT_TOPIC = "/robotlab/implement/lift"
IMPLEMENT_COLOR = ".75 .2 .1 1"
# Implement lift servo: joint velocity = gain × position error (1/s), capped.
LIFT_SERVO_GAIN_PER_S = 50.0


def add_trailer(
    model: ET.Element, trailer: dict[str, Any], properties: WheeledProperties
) -> None:
    """Towed trailer: links ``hitch_yaw`` and ``trailer`` on revolute yaw
    (body z) and pitch joints at the hitch; joint states on
    ``TRAILER_JOINT_TOPIC`` every step. Its wheel forces are Python's (one
    instantaneous wrench on ``<model>::trailer``); the trailer box and wheel
    bump stops collide in Gazebo."""
    hx, hy, hz = trailer["hitch_position_m"]
    hitch = element(model, "link", name="hitch_yaw")
    element(hitch, "pose", pose_text((hx, hy, hz, 0, 0, 0)))
    add_inertial(hitch, 1.0, (0.01, 0.01, 0.01))
    link = element(model, "link", name="trailer")
    centre = (hx - trailer["drawbar_m"], hy, hz - trailer["cg_below_hitch_m"])
    element(link, "pose", pose_text((*centre, 0, 0, 0)))
    add_inertial(link, trailer["mass_kg"], trailer["inertia_kg_m2"])
    _add_trailer_body(link, trailer)
    _add_trailer_wheels(link, trailer, properties)
    _add_hitch_joints(model, trailer)
    states = plugin(model, "joint-state-publisher", "JointStatePublisher")
    element(states, "topic", TRAILER_JOINT_TOPIC)
    for name in ("trailer_yaw", "trailer_pitch"):
        element(states, "joint_name", name)


def _add_trailer_body(link: ET.Element, trailer: dict[str, Any]) -> None:
    """The box, and the bar that connects it to the hitch."""
    size = trailer["size_m"]
    box(link, "trailer_body", size, TRAILER_COLOR)
    length = trailer["drawbar_m"] - size[0] / 2
    centre = (size[0] / 2 + length / 2, 0, trailer["cg_below_hitch_m"])
    box(
        link,
        "drawbar",
        [length, 0.12, 0.12],
        ".2 .2 .2 1",
        pose_text((*centre, 0, 0, 0)),
        collision=False,
    )


def _add_trailer_wheels(
    link: ET.Element, trailer: dict[str, Any], properties: WheeledProperties
) -> None:
    """Each wheel's bump stop at full compression and its visual at ride height."""
    radius, width = trailer["wheel_radius_m"], properties.wheel_width_m
    for wheel in trailer["wheels"]:
        name = f"trailer_wheel_{wheel['name']}"
        x, y, z = wheel["position_m"]
        stop = (x, y, z + properties.suspension.travel_m)
        add_wheel_collision(link, name, radius, width, stop)
        add_wheel_visual(link, name, radius, width, (x, y, z + properties.ride_drop_m))


def _add_hitch_joints(model: ET.Element, trailer: dict[str, Any]) -> None:
    """The trailer swings left and right (yaw), then up and down (pitch)."""
    pitch_pose = (trailer["drawbar_m"], 0, trailer["cg_below_hitch_m"])
    for name, parent, child, axis, limit_deg, position in (
        (
            "trailer_yaw",
            "base_link",
            "hitch_yaw",
            "0 0 1",
            trailer["yaw_limit_deg"],
            (0, 0, 0),
        ),
        (
            "trailer_pitch",
            "hitch_yaw",
            "trailer",
            "0 1 0",
            trailer["pitch_limit_deg"],
            pitch_pose,
        ),
    ):
        joint = element(model, "joint", name=name, type="revolute")
        fill(
            joint,
            dict(pose=pose_text((*position, 0, 0, 0)), parent=parent, child=child),
        )
        axis_element = element(joint, "axis")
        element(axis_element, "xyz", axis)
        limit = math.radians(limit_deg)
        fill(element(axis_element, "limit"), dict(lower=-limit, upper=limit))


def add_implement(model: ET.Element, implement: dict[str, Any]) -> None:
    """Rear hitch implement: a visual-only link (soil forces are Python's)
    on a vertical prismatic joint whose position follows the lift published
    on ``IMPLEMENT_LIFT_TOPIC`` (metres, ≤ 0 below raised)."""
    size = implement["size_m"]
    link = element(model, "link", name="implement")
    element(link, "pose", pose_text((*implement["hitch_position_m"], 0, 0, 0)))
    add_inertial(link, implement["mass_kg"], box_inertia(implement["mass_kg"], size))
    x, y, z = size
    # Frame beam on top and tines reaching down to the tool point.
    box(
        link,
        "frame",
        [x * 0.3, y, z * 0.2],
        IMPLEMENT_COLOR,
        pose_text((0, 0, z * 0.4, 0, 0, 0)),
        collision=False,
    )
    for side in (-0.35, 0.0, 0.35):
        box(
            link,
            f"tine_{side:+.2f}",
            [0.06, 0.06, z * 0.8],
            ".2 .2 .2 1",
            pose_text((0, side * y, -z * 0.1, 0, 0, 0)),
            collision=False,
        )
    _add_lift(model, implement)


def _add_lift(model: ET.Element, implement: dict[str, Any]) -> None:
    """Joint that raises and lowers the plough, and its controller."""
    joint = element(model, "joint", name="implement_lift", type="prismatic")
    element(joint, "parent", "base_link")
    element(joint, "child", "implement")
    axis = element(joint, "axis")
    element(axis, "xyz", "0 0 1")
    limit = element(axis, "limit")
    element(limit, "lower", -implement["lift_travel_m"] - 0.05)
    element(limit, "upper", 0.05)
    servo = plugin(model, "joint-position-controller", "JointPositionController")
    fill(
        servo,
        dict(
            joint_name="implement_lift",
            topic=IMPLEMENT_LIFT_TOPIC,
            use_velocity_commands="true",
            p_gain=LIFT_SERVO_GAIN_PER_S,
            cmd_max=4 * implement["lift_rate_mps"] + 0.5,
            cmd_min=-(4 * implement["lift_rate_mps"] + 0.5),
            initial_position=0.0,
        ),
    )
