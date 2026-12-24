"""Build the opponents of a race before Gazebo starts.

``ground_vehicle.opponents.mode`` picks one of two kinds (opponents.py):

- ``dynamic``: a full car with wheel forces and its own controller;
- ``kinematic``: a car that is moved along the track, which costs less time.
"""

from collections.abc import Callable
from typing import Any

from ...control.track_follower import KinematicTrackDriver
from ...core.algorithms import AlgorithmContext
from ...core.wheeled_vehicle import WheeledProperties
from ...evaluation.laps import LapTimer
from ...simulation.gazebo.body_drag import BurstImpulseWrench
from ...simulation.gazebo.odometry import OdometryVelocityFix
from ...simulation.gazebo.stepping import TrackedNode
from ...simulation.gazebo.wheeled_vehicle import OPPONENT_COMMAND_TOPIC, opponent_name
from ...simulation.wheeled.ground import GroundModel
from .controllers import BUILTIN_CONTROLLERS
from .opponents import (
    KinematicOpponent,
    Opponent,
    build_opponent_controller,
    opponent_options,
)


def build_opponents(
    settings: dict[str, Any],
    vehicle: WheeledProperties,
    context: AlgorithmContext,
    ground: GroundModel,
    node: TrackedNode,
    wrench_for: Callable[[str], BurstImpulseWrench],
) -> list[Any]:
    """Every configured opponent. ``wrench_for(link)`` applies wheel forces
    to a Gazebo link, for example ``"car_opponent_1::base_link"``."""
    if settings["ground_vehicle"]["opponents"]["mode"] == "kinematic":
        return _kinematic_opponents(settings, vehicle, context, ground, node)
    return _dynamic_opponents(settings, vehicle, context, wrench_for)


def opponent_period_ns(settings: dict[str, Any]) -> float:
    """Time between two position messages of an opponent (ns): that of our
    own vehicle when dynamic, the update period when kinematic."""
    section = settings["ground_vehicle"]["opponents"]
    if section["mode"] == "kinematic":
        return 1e9 / section["update_rate_hz"]
    return 1e9 / settings["control"]["odometry_rate_hz"]


def _dynamic_opponents(
    settings: dict[str, Any],
    vehicle: WheeledProperties,
    context: AlgorithmContext,
    wrench_for: Callable[[str], BurstImpulseWrench],
) -> list[Any]:
    section = settings["ground_vehicle"]["opponents"]
    opponents: list[Any] = []
    for index in range(section["count"]):
        name = opponent_name(vehicle, index + 1)
        opponents.append(
            Opponent(
                name=name,
                index=index + 1,
                controller=build_opponent_controller(
                    section["controller"],
                    BUILTIN_CONTROLLERS,
                    context,
                    opponent_options(settings, index),
                ),
                wrench=wrench_for(f"{name}::base_link"),
                laps=LapTimer(context.track) if context.track else None,
                control_period_ns=round(1e9 / settings["control"]["control_rate_hz"]),
                odometry_fix=OdometryVelocityFix(),
            )
        )
    return opponents


def _kinematic_opponents(
    settings: dict[str, Any],
    vehicle: WheeledProperties,
    context: AlgorithmContext,
    ground: GroundModel,
    node: TrackedNode,
) -> list[Any]:
    """Each one sends its own speed commands to Gazebo's VelocityControl."""
    section = settings["ground_vehicle"]["opponents"]
    hubs = vehicle.hub_positions_m()[:, :2]
    opponents: list[Any] = []
    for index in range(section["count"]):
        name = opponent_name(vehicle, index + 1)
        opponents.append(
            KinematicOpponent(
                name=name,
                driver=KinematicTrackDriver(context, opponent_options(settings, index)),
                publish=_twist_publisher(
                    node, OPPONENT_COMMAND_TOPIC.format(name=name)
                ),
                height_m=ground.height,
                hub_xy_m=hubs,
                laps=LapTimer(context.track) if context.track else None,
                odometry_fix=OdometryVelocityFix(),
            )
        )
    return opponents


def _twist_publisher(node: TrackedNode, topic: str) -> Callable[[dict], None]:
    """``publish(fields)`` sending ``dict(linear=(x, y, z), angular=(x, y,
    z))`` as a gz Twist on ``topic``; raises RuntimeError if it fails."""
    from gz.msgs10.twist_pb2 import Twist

    publisher = node.advertise(topic, Twist)

    def publish(fields: dict) -> None:
        message = Twist()
        for part in ("linear", "angular"):
            target = getattr(message, part)
            target.x, target.y, target.z = fields[part]
        if not publisher.publish(message):
            raise RuntimeError(f"Unable to publish {topic}")

    return publish
