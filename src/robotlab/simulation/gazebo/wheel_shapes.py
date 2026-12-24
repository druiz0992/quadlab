"""Wheel shapes of cars, tractors, and trailers."""

import xml.etree.ElementTree as ET

from .sdf import add_color, cylinder, pose_text

TYRE_COLOR = ".08 .08 .08 1"
# A cylinder's axis is its z: rolling it by 90° puts it along body y.
QUARTER_TURN_RAD = 1.5707963


def add_wheel_collision(
    link: ET.Element,
    name: str,
    radius_m: float,
    width_m: float,
    position_m: tuple[float, float, float],
) -> ET.Element:
    """Collision cylinder; returned so the caller can set its friction."""
    pose = pose_text((*position_m, QUARTER_TURN_RAD, 0, 0))
    return cylinder(link, name, "collision", radius_m, width_m, pose)


def add_wheel_visual(
    link: ET.Element,
    name: str,
    radius_m: float,
    width_m: float,
    position_m: tuple[float, float, float],
) -> None:
    """Visible tyre ``<name>_visual``; it does not collide."""
    pose = pose_text((*position_m, QUARTER_TURN_RAD, 0, 0))
    visual = cylinder(link, f"{name}_visual", "visual", radius_m, width_m, pose)
    add_color(visual, TYRE_COLOR)
