"""``summary.json`` of a wheeled-robot mission, assembled from the finished loop.

Pure data assembly in a fixed key order; the health verdict is computed
once here (see evaluation/health.py). Shares the sensor-model entries
with the multirotor summary (``run_summary.py``).
"""

import time
from typing import Any

from ...simulation.gazebo.config import sample_timing_warnings
from ..multirotor.run_summary import algorithms_entry, state_source


def build_wheeled_summary(loop: Any, metrics: dict[str, Any]) -> dict[str, Any]:
    """The run summary of a ``WheeledMissionLoop`` after shutdown.

    Each group below adds some entries; together they keep the file's order.
    """
    sensors = loop.parts.pipeline.summary()
    return dict(
        **_outcome(loop),
        **_setup(loop, metrics),
        **_vehicles(loop),
        **_messages(loop),
        **_sensors(loop, sensors),
        **_drive(loop, sensors),
    )


def _outcome(loop: Any) -> dict[str, Any]:
    """How the run ended, and the health verdict."""
    parts, exit_reason = loop.parts, loop.final_exit_reason
    return dict(
        completed=loop.completed,
        health=parts.health.summary(
            completed=loop.completed,
            exit_reason=exit_reason,
            dropped=dict(parts.ingress.dropped),
            ordering_timeouts=parts.orderer.barrier_timeouts,
        ),
        exit_reason=exit_reason,
    )


def _setup(loop: Any, metrics: dict[str, Any]) -> dict[str, Any]:
    """Which robot drove, with which algorithms, and the scores."""
    parts, settings = loop.parts, loop.settings
    config, vehicle = parts.config, parts.model.properties
    return dict(
        robot=dict(
            kind=vehicle.kind,
            model=vehicle.model_name,
            steering_layout=vehicle.steering_layout,
            mass_kg=vehicle.mass_kg,
            wheels=list(vehicle.wheel_names),
        ),
        # The true (simulated) vehicle's draws; robot.mass_kg is the true mass.
        randomization=parts.randomization_draws or None,
        control_mode="wheel-commands",
        state_source=state_source(settings, parts.stack),
        algorithms=_wheeled_algorithms(settings, parts),
        sensor_bus=parts.stack.bus.summary() if parts.stack.bus is not None else None,
        algorithm_debug_entries=parts.debug.entries,
        replay=parts.replay.summary() if parts.replay is not None else None,
        metrics=metrics,
        drone_config_sha256=config.content_hash,
    )


def _vehicles(loop: Any) -> dict[str, Any]:
    """Commands and speed, laps, opponents, plough, and trailer."""
    parts = loop.parts
    return dict(
        control_ticks=loop.counts["control_ticks"],
        limited_commands=dict(loop._limited),
        wrench_messages=parts.wrench.messages,
        max_speed_mps=loop.max_speed_mps,
        track=parts.laps.summary() if parts.laps is not None else None,
        opponents=[o.summary() for o in parts.opponents],
        implement=parts.implement.summary() if parts.implement is not None else None,
        trailer=parts.trailer.summary() if parts.trailer is not None else None,
        wheel_encoders=parts.encoders.summary(),
    )


def _messages(loop: Any) -> dict[str, Any]:
    """Messages received from Gazebo, lost, and put in order."""
    parts = loop.parts
    return dict(
        messages={k: v for k, v in loop.counts.items() if k != "control_ticks"},
        dropped=dict(parts.ingress.dropped),
        message_ordering=parts.orderer.summary(),
    )


def _sensors(loop: Any, sensors: dict[str, Any]) -> dict[str, Any]:
    """What the sensor models did."""
    names = (
        "gps_dropout",
        "imu_errors",
        "gps_errors",
        "gps_multipath",
        "imu_faults",
        "baro_errors",
        "magnetometer_errors",
        "magnetic_anomalies",
        "lidar_effects",
        "imu_temperature",
        "gps_receiver",
        "imu_imperfections",
        "camera_effects",
    )
    return dict(
        {name: sensors[name] for name in names},
        odometry_startup_corrections=loop.parts.odometry_fix.corrected_samples,
    )


def _drive(loop: Any, sensors: dict[str, Any]) -> dict[str, Any]:
    """Times, collisions, final position, and warnings."""
    settings = loop.settings
    return dict(
        sim_start=loop.first_time,
        sim_end=loop.last_time,
        collisions=loop.collisions,
        wall_seconds=time.monotonic() - loop.started,
        real_time=dict(
            target_factor=settings["simulation"]["real_time_factor"],
            achieved_factor=loop.achieved_real_time_factor,
        ),
        loop_timing=loop.timing.summary(),
        lockstep=loop.stepper.summary() if loop.stepper is not None else None,
        final_position=loop.positions[-1].tolist() if loop.positions else None,
        left_ground_area_s=loop.left_ground_s,
        calibration_warnings=sensors["calibration_warnings"],
        sample_timing_warnings=sample_timing_warnings(settings),
        imu_startup_gyro_bias_rad_s=sensors["imu_startup_gyro_bias_rad_s"],
    )


def _wheeled_algorithms(settings: dict[str, Any], parts: Any) -> dict[str, Any]:
    """Estimator entries as for multirotors; the controller is the wheeled one."""
    entry = algorithms_entry(settings, parts.stack)
    controller = parts.controller
    entry["controller"] = settings["algorithms"]["controller"] or (
        "keyboard" if controller is not None else "none"
    )
    entry["controller_summary"] = (
        controller.summary()
        if controller is not None and hasattr(controller, "summary")
        else None
    )
    return entry
