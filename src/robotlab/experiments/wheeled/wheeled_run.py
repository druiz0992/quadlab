"""One wheeled-robot mission (rover, car, tractor) in Gazebo.

``run_wheeled`` lists the steps, from the loaded settings to the results.
The parts of the mission are built in ``wheeled_parts.py`` and
``opponent_parts.py``, the controller is chosen in ``controllers.py``, and
``wheeled_mission.py`` runs them.

Shared with drones: the world file, the Gazebo process and lockstep, the
sensor pipeline, estimator plug-ins, metrics, and the health verdict. Only
for wheeled robots: the wheel model in Python (``simulation/wheeled/``),
wheel encoders, the controller contract (``control/wheeled.py``), the
driving window, and the Rerun layout.

Options that do not fit together raise ValueError before Gazebo is checked
for or any window opens.
"""

from typing import Any

import numpy as np

from ...core.wheeled_vehicle import WheeledProperties
from ...simulation.gazebo.config import DroneConfig
from ..common.mission_setup import (
    preview_only,
    private_node,
    report_results,
    require_simulator,
    run_loop,
)
from ..common.run_setup import PreparedWorld, prepare_world
from ..common.sensor_pipeline import TruthSnapshot
from .wheeled_mission import WheeledMissionLoop
from .wheeled_parts import WheeledRun, build_recorder, build_wheeled_parts


def validate_wheeled_run(
    args: Any, config: DroneConfig, has_command_source: bool
) -> None:
    """Reject options a wheeled robot does not support (ValueError)."""
    settings = config.data
    kind = config.kind
    if args.world:
        raise ValueError(
            f"{kind}: needs a generated world (the wheel model reads the scene); omit --world"
        )
    if args.control_mode != "velocity":
        raise ValueError(f"{kind}: --control-mode applies to multirotors only")
    if has_command_source:
        raise ValueError(f"{kind}: programmatic command sources are multirotor-only")
    if args.keyboard and args.edit:
        raise ValueError("--keyboard requires mission mode; omit --edit")
    if settings["randomization"]["enabled"]:
        raise ValueError(
            f"{kind}: randomization is the multirotor section; "
            "use ground_vehicle.randomization"
        )
    if settings["mission"]["type"] != "none":
        raise ValueError(
            f"{kind}: mission references are multirotor-only; "
            "use ground_vehicle.route for a reference path"
        )
    if not np.isfinite(args.duration) or args.duration <= 0:
        raise ValueError("Duration must be positive")


def run_wheeled(
    args: Any, config: DroneConfig, has_command_source: bool = False
) -> dict[str, Any] | None:
    """Generate, edit, or drive one wheeled-robot mission; returns
    ``summary.json``, or None for ``--generate-only`` and ``--edit``."""
    validate_wheeled_run(args, config, has_command_source)
    prepared = prepare_world(args, config, rotor_mode=False)
    if preview_only(args, prepared.world):
        return None
    require_simulator()
    nominal, vehicle = config.wheeled, prepared.true_config.wheeled
    if nominal is None or vehicle is None:
        raise ValueError("wheeled run without wheeled properties")
    window = _open_window(config.kind, nominal) if args.keyboard else None
    try:
        return _drive(args, config, prepared, nominal, vehicle, window)
    finally:
        if window is not None:
            window.close()


def _open_window(kind: str, vehicle: WheeledProperties) -> Any:
    from ...visualization.driving_keyboard import DrivingKeyboardWindow

    return DrivingKeyboardWindow(f"{kind} driving", vehicle.steering_layout)


def _drive(
    args: Any,
    config: DroneConfig,
    prepared: PreparedWorld,
    nominal: WheeledProperties,
    vehicle: WheeledProperties,
    window: Any | None,
) -> dict[str, Any]:
    """Build the parts, run the mission, and print the results.

    Gazebo and the wheel model simulate ``vehicle`` (possibly randomized);
    algorithms only know ``nominal`` (simulation/randomization.py).
    """
    run = WheeledRun(
        args=args,
        config=config,
        prepared=prepared,
        nominal=nominal,
        vehicle=vehicle,
        window=window,
        recorder=build_recorder(args, vehicle, prepared),
        node=private_node(),
        truth=TruthSnapshot(),
    )
    summary = run_loop(WheeledMissionLoop(build_wheeled_parts(run)), prepared.output)
    report_results(
        prepared.output,
        f"Messages: {summary['messages']}; "
        f"max speed {summary['max_speed_mps']:.2f} m/s",
        summary["health"],
    )
    return summary
