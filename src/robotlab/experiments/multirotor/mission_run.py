"""One drone mission in Gazebo, from the loaded settings to the results.

``fly`` lists the steps. The parts of the mission are built in
``mission_parts.py``, and ``mission_loop.py`` runs them.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ...simulation.gazebo.config import DroneConfig
from ...simulation.gazebo.plugins import lockstep_barrier
from ...simulation.powertrain import Powertrain
from ..common.mission_setup import (
    build_powertrain,
    preview_only,
    private_node,
    report_results,
    require_simulator,
    run_loop,
)
from ..common.run_setup import prepare_world, validate_run
from ..common.sensor_pipeline import TruthSnapshot
from .mission_loop import MissionLoop
from .race import result_table
from .mission_parts import DroneRun, build_parts, build_recorder

if TYPE_CHECKING:  # run.py imports this module
    from ..run import GazeboConfig

# Sensors that must have delivered data by the end of a completed flight.
CHECKED_SENSORS = (
    "imu",
    "gps",
    "baro",
    "magnetometer",
    "rangefinder",
    "optical_flow",
    "airspeed",
    "camera",
    "lidar",
)


def fly(
    args: "GazeboConfig",
    config: DroneConfig,
    open_keyboard: Callable[[], Any] | None,
    command_source: Callable[[float], Any] | None,
) -> dict[str, Any] | None:
    """Generate, edit, or fly one drone mission with the loaded ``config``
    (dispatched from run.py); returns ``summary.json``, or None for
    ``--generate-only`` and ``--edit``."""
    settings = config.data
    mode = validate_run(args, settings, command_source is not None)
    barrier = lockstep_barrier(settings)
    prepared = prepare_world(args, config, mode.rotor_mode)
    if preview_only(args, prepared.world):
        return None
    # Reject mode conflicts before checking for Gazebo or opening windows
    # (the keyboard window, and the recorder's Rerun viewer).
    powertrain = build_powertrain(
        config, prepared.terrain, overridable=bool(args.keyboard)
    )
    if not mode.rotor_mode:
        check_velocity_mode(settings, powertrain)
    require_simulator()
    keyboard = open_keyboard() if open_keyboard is not None else None
    if keyboard is not None:
        keyboard.pilot_rates = settings["pilot"]
    run = DroneRun(
        args=args,
        config=config,
        prepared=prepared,
        mode=mode,
        barrier=barrier,
        keyboard=keyboard,
        command_source=command_source,
        powertrain=powertrain,
        recorder=build_recorder(args, config, prepared.world, prepared.output),
        node=private_node(),
        truth=TruthSnapshot(),
    )
    loop = MissionLoop(build_parts(run))
    summary = run_loop(loop, prepared.output)
    if loop.completed:
        check_sensor_data(settings["sensors"], loop)
    report_results(
        prepared.output,
        f"Messages: {dict(loop.counts)}; contact samples: {len(loop.collisions)}",
        summary["health"],
    )
    if "race" in summary:
        print(result_table(summary["race"]))
    return summary


def check_velocity_mode(settings: dict[str, Any], powertrain: Powertrain) -> None:
    """Raise ValueError for models that need rotor commands from Python.

    In velocity mode Gazebo's own controller drives the rotors, so these
    models would have no effect.
    """
    if powertrain.enabled:
        raise ValueError(
            "battery, ground effect, motor faults, translational lift, and vortex "
            "ring state require rotor-thrust or keyboard mode"
        )
    if settings["fixed_wing"]["enabled"]:
        raise ValueError("fixed_wing needs rotor-thrust mode")


def check_sensor_data(sensors: dict[str, Any], loop: MissionLoop) -> None:
    """Raise RuntimeError if an enabled sensor never sent a message."""
    expected = {"odometry"} | {
        name for name in CHECKED_SENSORS if sensors[name]["enabled"]
    }
    missing = expected - loop.counts.keys()
    if missing:
        raise RuntimeError(
            f"Flight ran but sensors had no data: {sorted(missing)}. "
            f'See {loop.parts.output / "gazebo.log"}'
        )
