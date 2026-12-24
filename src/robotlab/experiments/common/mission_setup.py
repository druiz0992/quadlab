"""Set-up and reporting steps shared by drone and wheeled-robot missions.

A Gazebo mission runs in this order; each robot adds its own parts:

1. ``run_setup.py`` checks the options and writes the world file;
2. ``preview_only`` handles ``--generate-only`` and ``--edit``;
3. ``require_simulator`` checks that Gazebo is installed;
4. ``private_node`` connects to Gazebo;
5. the robot's parts are built, using ``build_powertrain`` and
   ``build_pipeline`` from here;
6. ``run_loop`` runs the mission and ``report_results`` prints the outcome.
"""

from collections.abc import Callable
import os
from pathlib import Path
from typing import Any, Protocol
import uuid

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ...simulation.gazebo.config import DroneConfig
from ...simulation.gazebo.stepping import TrackedNode
from ...simulation.gazebo.world import world_elevation_m
from ...simulation.powertrain import Powertrain
from ...simulation.terrain import Terrain
from .gazebo_helpers import edit_world, print_health, require_gz
from .run_setup import PreparedWorld
from .sensor_pipeline import SensorPipeline, TruthSnapshot


class RunnableLoop(Protocol):
    """A mission loop. ``summary`` is None until the results are written."""

    summary: dict[str, Any] | None

    def run(self) -> dict[str, Any]: ...


def preview_only(args: Any, world: Path) -> bool:
    """Handle ``--generate-only`` and ``--edit``.

    Returns True when one was asked for: there is then no mission to run.
    Raises ValueError for ``--edit`` with ``--headless``.
    """
    if args.generate_only:
        print(world)
        return True
    if args.edit:
        if args.headless:
            raise ValueError("--edit needs a desktop window; omit --headless")
        require_gz()
        edit_world(world)
        return True
    return False


def require_simulator() -> None:
    """Raise ValueError if Gazebo or its Python bindings are missing."""
    require_gz()
    try:
        import gz.msgs10.twist_pb2  # noqa: F401
        import gz.transport13  # noqa: F401
    except ImportError as error:
        raise ValueError(
            f"{error}. Install .[gazebo] and source the Gazebo/ROS environment."
        )


def private_node() -> TrackedNode:
    """A Gazebo connection that only this run can see.

    Each run gets its own partition name, so two runs on one computer do not
    receive each other's messages. The Gazebo process started later inherits
    the name through the environment. The node remembers its publishers:
    lockstep waits until Gazebo listens to all of them.
    """
    from gz.transport13 import Node

    os.environ["GZ_PARTITION"] = "robotlab_" + uuid.uuid4().hex
    os.environ.setdefault("GZ_IP", "127.0.0.1")
    return TrackedNode(Node())


def recorder_headless(args: Any) -> bool:
    """Whether to record without opening the Rerun window."""
    return args.headless and not (args.rerun or args.keyboard)


def build_powertrain(
    config: DroneConfig, terrain: Terrain | None, *, overridable: bool = False
) -> Powertrain:
    """Battery, motor faults, and rotor effects of the nominal vehicle.

    ``overridable`` keeps the model active so keyboard effects can use it.
    """
    settings = config.data
    return Powertrain(
        config.properties,
        settings["battery"],
        settings["aerodynamics"]["ground_effect"],
        settings["motors"]["faults"],
        overridable=overridable,
        aerodynamics=settings["aerodynamics"],
        terrain=terrain,
        ambient_c=settings["environment"]["ambient_temperature_c"],
        forward_figure_of_merit=settings["motors"]["forward_figure_of_merit"],
    )


def build_pipeline(
    config: DroneConfig,
    prepared: PreparedWorld,
    *,
    recorder: Any,
    powertrain: Powertrain,
    truth: TruthSnapshot,
    current_wind: Callable[[], NDArray[np.float64]],
) -> SensorPipeline:
    """Sensor error and fault models, recording, and delivery to algorithms.

    ``current_wind()`` is the wind at the vehicle (m/s, world axes).
    """
    imu_mount = prepared.true_config.data["sensors"]["imu"]["mount"]
    return SensorPipeline(
        config.data,
        scene=prepared.scene,
        terrain=prepared.terrain,
        # Barometer datum: the world's sea-level elevation.
        elevation_m=world_elevation_m(prepared.world),
        propeller_radius_m=config.properties.propeller_diameter / 2,
        recorder=recorder,
        powertrain=powertrain,
        current_wind=current_wind,
        truth=truth,
        true_imu_mount=Rotation.from_euler(
            "xyz", imu_mount["rotation_deg"], degrees=True
        ),
    )


def run_loop(loop: RunnableLoop, output: Path) -> dict[str, Any]:
    """Run the mission and return its summary.

    ``summary.json`` is also written when the run fails. In that case, print
    where it is and pass the error on.
    """
    try:
        return loop.run()
    except BaseException:
        if loop.summary is not None:
            print(f"Results: {output}")
            print_health(loop.summary["health"])
        raise


def report_results(output: Path, messages: str, health: dict[str, Any]) -> None:
    """Print the results folder, the ``messages`` line, and the health verdict."""
    print(f"Results: {output}")
    print(messages)
    print_health(health)
