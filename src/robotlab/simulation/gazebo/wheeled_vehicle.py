"""SDF for a ray-cast wheeled vehicle (rover, car, tractor).

One rigid link, ``base_link``, carries the whole vehicle mass and inertia
at its origin (the centre of mass; odometry and Python wrenches refer to
it). It has

- the body collision box ``body`` (watched by the contact sensor, so a
  rollover or bottoming out is reported like a drone crash);
- per wheel a collision cylinder ``wheel_<name>`` at the hub position with
  the suspension fully compressed: it touches the ground only when the
  suspension bottoms out (a bump stop), and it stops the vehicle at walls;
- wheel visuals at static ride height (Gazebo does not spin or steer them;
  Rerun draws the live wheel state);
- the configured sensors (``body_sensors.py``) and the
  OdometryPublisher on ``/robotlab/odometry``;
- for tractors, a trailer or plough (``hitch_models.py``).

Wheel forces are not Gazebo contacts: Python applies them through
ApplyLinkWrench (see simulation/wheeled/model.py).
"""

from typing import Any
import xml.etree.ElementTree as ET

from ...core.wheeled_vehicle import WheeledProperties
from ..wheeled.spawn import SpawnPose
from .body_sensors import add_body_sensors
from .hitch_models import add_implement, add_trailer
from .sdf import add_inertial, box, element, fill, plugin, pose_text
from .vehicle import add_odometry
from .wheel_shapes import add_wheel_collision, add_wheel_visual

KIND_COLORS = {
    "rover": ".85 .55 .1 1",
    "car": ".8 .1 .1 1",
    "tractor": ".15 .55 .25 1",
}
# Opponent body colours, in order (the ego keeps its kind colour).
OPPONENT_COLORS = (
    ".1 .3 .85 1",
    ".95 .75 .1 1",
    ".55 .2 .7 1",
    ".1 .65 .65 1",
    ".9 .45 .1 1",
    ".35 .35 .35 1",
    ".95 .95 .95 1",
)
OPPONENT_ODOMETRY_TOPIC = "/robotlab/opponents/{name}/odometry"
# Body-frame velocity commands of a kinematic opponent (VelocityControl).
OPPONENT_COMMAND_TOPIC = "/robotlab/opponents/{name}/cmd_vel"
# Friction of the bump-stop cylinders (rubber on ground, sliding).
BUMP_STOP_FRICTION = 0.7


def opponent_name(properties: WheeledProperties, index: int) -> str:
    """Gazebo model name of opponent ``index`` (1-based): ``car_1``, ..."""
    return f"{properties.model_name}_{index}"


def build_wheeled_vehicle(
    world: ET.Element,
    properties: WheeledProperties,
    settings: dict[str, Any],
    pose: SpawnPose,
    *,
    name: str | None = None,
    sensors: bool = True,
    odometry_topic: str = "/robotlab/odometry",
    color: str | None = None,
    kinematic_rate_hz: float | None = None,
) -> ET.Element:
    """Add the vehicle model to ``world`` (see module docs).

    Opponents pass their ``name``, ``sensors=False`` (truth odometry only,
    on ``odometry_topic``), and a body ``color``. Kinematic opponents also
    pass ``kinematic_rate_hz``: no gravity, a VelocityControl system on
    ``OPPONENT_COMMAND_TOPIC``, and odometry at that rate.
    """
    model = element(world, "model", name=name or properties.model_name)
    element(model, "pose", pose_text((*pose.position_m, 0, 0, pose.yaw_rad)))
    base = element(model, "link", name="base_link")
    add_inertial(base, properties.mass_kg, properties.inertia_kg_m2)
    _add_chassis(base, properties, color or KIND_COLORS[properties.kind])
    # Kinematic opponents are obstacles: the body box is their only
    # collision (fewer contact pairs for Gazebo).
    _add_wheels(base, properties, collisions=kinematic_rate_hz is None)
    if sensors:
        add_body_sensors(base, settings["sensors"])
        _add_hitched(model, settings["ground_vehicle"], properties)
    rate_hz = settings["control"]["odometry_rate_hz"]
    if kinematic_rate_hz is not None:
        _add_velocity_control(model, base)
        rate_hz = kinematic_rate_hz
    add_odometry(model, rate_hz, odometry_topic)
    return model


def _add_chassis(base: ET.Element, properties: WheeledProperties, color: str) -> None:
    """The body box, and a light stripe that shows where the front is."""
    size, (x, y, z) = properties.collision_size_m, properties.collision_offset_m
    box(base, "body", list(size), color, pose_text((x, y, z, 0, 0, 0)))
    # The stripe covers the front half of the top.
    stripe = (x + size[0] / 4, y, z + size[2] / 2 + 0.005)
    box(
        base,
        "nose",
        [size[0] / 2, size[1] / 6, 0.01],
        ".95 .95 .95 1",
        pose_text((*stripe, 0, 0, 0)),
        collision=False,
    )


def _add_wheels(
    base: ET.Element, properties: WheeledProperties, collisions: bool = True
) -> None:
    """Bump-stop collisions at full compression (unless ``collisions`` is
    False); visuals at ride height."""
    radius, width = properties.tyre.radius_m, properties.wheel_width_m
    travel, sag = properties.suspension.travel_m, properties.ride_drop_m
    for wheel in properties.wheels:
        name = f"wheel_{wheel.name}"
        x, y, z = wheel.position_m
        if collisions:
            stop = add_wheel_collision(base, name, radius, width, (x, y, z + travel))
            friction = element(element(element(stop, "surface"), "friction"), "ode")
            fill(friction, dict(mu=BUMP_STOP_FRICTION, mu2=BUMP_STOP_FRICTION))
        add_wheel_visual(base, name, radius, width, (x, y, z + min(sag, travel)))


def _add_hitched(
    model: ET.Element, ground_vehicle: dict[str, Any], properties: WheeledProperties
) -> None:
    """The plough and the trailer, when configured."""
    implement, trailer = ground_vehicle["implement"], ground_vehicle["trailer"]
    if implement["enabled"]:
        add_implement(model, implement)
    if trailer["enabled"]:
        add_trailer(model, trailer, properties)


def _add_velocity_control(model: ET.Element, base: ET.Element) -> None:
    """Moving obstacle: Python commands the body velocity (including the
    vertical ground-following term), so gravity stays off."""
    element(base, "gravity", "false")
    velocity = plugin(model, "velocity-control", "VelocityControl")
    topic = OPPONENT_COMMAND_TOPIC.format(name=model.get("name"))
    element(velocity, "topic", topic)
