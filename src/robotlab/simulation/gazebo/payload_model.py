"""Payload box under a drone, fixed to the body or hanging from a cable.

The box is its own Gazebo model, so it can be dropped and picked up again.
``payload.py`` sends the drop and winch commands during the flight.
"""

from collections.abc import Sequence
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import NDArray

from .sdf import add_inertial, box, box_inertia, element, fill, joined, plugin

HOOK_RADIUS_M = 0.03
# The cable and hook weigh almost nothing, but Gazebo needs some inertia.
LIGHT_INERTIA_KG_M2 = (1e-5, 1e-5, 1e-5)


def hook_offset(payload: dict[str, Any]) -> NDArray[np.float64]:
    """Hook position relative to the body origin at start (cable straight down)."""
    tether = payload["tether"]
    if not tether["enabled"]:
        return np.asarray(payload["offset_m"], float)
    return np.asarray(tether["anchor_m"], float) - [
        0.0,
        0.0,
        tether["initial_length_m"],
    ]


def payload_offset(payload: dict[str, Any]) -> NDArray[np.float64]:
    """Payload centre relative to the body origin at start."""
    if not payload["tether"]["enabled"]:
        return np.asarray(payload["offset_m"], float)
    below = HOOK_RADIUS_M + payload["size_m"][2] / 2
    return hook_offset(payload) - [0.0, 0.0, below]


def add_payload(
    world: ET.Element, payload: dict[str, Any], drone_position_m: Sequence[float]
) -> None:
    """The payload box, placed under the drone spawned at ``drone_position_m``."""
    x, y, z = np.asarray(drone_position_m) + payload_offset(payload)
    model = element(world, "model", name="payload")
    element(model, "pose", f"{x} {y} {z} 0 0 0")
    link = element(model, "link", name="link")
    mass, size = payload["mass_kg"], payload["size_m"]
    add_inertial(link, mass, box_inertia(mass, size))
    box(link, "box", size, ".95 .75 .1 1")


def add_payload_mount(drone: ET.Element, payload: dict[str, Any]) -> None:
    """The cable if there is one, and the joint that holds or drops the box."""
    tethered = payload["tether"]["enabled"]
    if tethered:
        add_tether(drone, payload["tether"])
    joint = plugin(drone, "detachable-joint", "DetachableJoint")
    fill(
        joint,
        dict(
            parent_link="hook" if tethered else "base_link",
            child_model="payload",
            child_link="link",
            detach_topic="/robotlab/payload/detach",
            attach_topic="/robotlab/payload/attach",
        ),
    )


def add_tether(drone: ET.Element, tether: dict[str, Any]) -> None:
    """Cable as a variable-length spherical pendulum ending in a hook.

    A ball joint at the winch anchor lets the cable swing; a prismatic joint
    along it is the winch (joint position = length − initial length), driven
    by JointPositionController on /model/drone/joint/winch/0/cmd_pos. The
    cable is rigid (cannot go slack). Effort limits are required for velocity
    commands to respect the joint limits (Gazebo error otherwise).
    """
    anchor = np.asarray(tether["anchor_m"], float)
    cable = element(drone, "link", name="tether")
    element(cable, "pose", joined(anchor) + " 0 0 0")
    add_inertial(cable, 0.01, LIGHT_INERTIA_KG_M2)
    ball = element(drone, "joint", name="tether_ball", type="ball")
    element(ball, "parent", "base_link")
    element(ball, "child", "tether")
    damping = element(element(ball, "axis"), "dynamics")
    element(damping, "damping", tether["swing_damping"])
    hook = element(drone, "link", name="hook")
    element(
        hook,
        "pose",
        joined(anchor - [0, 0, tether["initial_length_m"]]) + " 0 0 0",
    )
    add_inertial(hook, 0.02, LIGHT_INERTIA_KG_M2)
    visual = element(hook, "visual", name="hook_visual")
    element(element(element(visual, "geometry"), "sphere"), "radius", HOOK_RADIUS_M)
    _add_winch(drone, tether)


def _add_winch(drone: ET.Element, tether: dict[str, Any]) -> None:
    """Joint that makes the cable longer or shorter, and its controller."""
    winch = element(drone, "joint", name="winch", type="prismatic")
    element(winch, "parent", "tether")
    element(winch, "child", "hook")
    axis = element(winch, "axis")
    element(axis, "xyz", "0 0 -1")
    limit = element(axis, "limit")
    element(limit, "lower", 0.1 - tether["initial_length_m"])
    element(limit, "upper", tether["max_length_m"] - tether["initial_length_m"])
    element(limit, "effort", 1e6)
    controller = plugin(drone, "joint-position-controller", "JointPositionController")
    fill(
        controller,
        dict(
            joint_name="winch",
            use_velocity_commands="true",
            p_gain=5.0,
            cmd_max=tether["winch_speed_mps"],
            cmd_min=-tether["winch_speed_mps"],
        ),
    )
