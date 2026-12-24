"""``summary.json`` of a Gazebo mission, assembled from the finished loop.

Pure data assembly: every entry comes from a component's own ``summary()``
or from loop state, in a fixed key order. The health verdict is computed
here, once, at the end of the run (see evaluation/health.py).
"""

import time
from typing import Any

from ...simulation.gazebo.config import sample_timing_warnings
from ...simulation.gazebo.config.entries import STATE_PARTS
from ..common.exit_reason import final_exit_reason


def build_summary(loop: Any, metrics: dict[str, Any]) -> dict[str, Any]:
    """The run summary of a ``MissionLoop`` after shutdown.

    Each group below adds some entries; together they keep the file's order.
    """
    sensors = loop.parts.pipeline.summary()
    return dict(
        **_outcome(loop),
        **_setup(loop, metrics),
        **_commands(loop),
        **_messages(loop),
        **_sensors_and_vehicle(loop, sensors),
        **_flight(loop, sensors),
        **_race(loop),
    )


def _outcome(loop: Any) -> dict[str, Any]:
    """How the run ended, and the health verdict."""
    parts, exit_reason = loop.parts, loop.final_exit_reason
    thrust = loop.thrust_control
    return dict(
        completed=loop.completed,
        health=parts.health.summary(
            completed=loop.completed,
            exit_reason=exit_reason,
            dropped=dict(
                parts.ingress.dropped,
                command_events=thrust.dropped_events if thrust else 0,
            ),
            ordering_timeouts=(
                parts.orderer.barrier_timeouts if parts.orderer is not None else 0
            ),
        ),
        exit_reason=exit_reason,
    )


def _setup(loop: Any, metrics: dict[str, Any]) -> dict[str, Any]:
    """What flew: control mode, algorithms, and scores."""
    parts, settings = loop.parts, loop.settings
    args, config, rotor_mode = parts.args, parts.config, parts.rotor_mode
    return dict(
        control_mode="rotor-thrust" if rotor_mode else "velocity",
        state_source=state_source(settings, parts.stack),
        algorithms=algorithms_entry(settings, parts.stack),
        sensor_bus=parts.stack.bus.summary() if parts.stack.bus is not None else None,
        replay=parts.replay.summary() if parts.replay is not None else None,
        algorithm_debug_entries=parts.debug.entries,
        randomization=parts.randomization_draws or None,
        esc=_esc(parts),
        metrics=metrics,
        drone_config_sha256=config.content_hash if not args.world else None,
    )


def _commands(loop: Any) -> dict[str, Any]:
    """Thrust commands and their timing (None in velocity mode)."""
    timing, rotor_mode = loop.settings["control"], loop.parts.rotor_mode
    thrust, control_loop = loop.thrust_control, loop.control_loop
    return dict(
        saturated_commands=(
            control_loop.stats["saturated_ticks"] if control_loop else 0
        ),
        control_timing=control_loop.summary() if control_loop else None,
        dropped_command_events=thrust.dropped_events if thrust else 0,
        thrust_publish_rate_hz=timing["publish_rate_hz"] if rotor_mode else None,
        command_lifetime_sim_s=(
            timing["command_lifetime_sim_s"] if rotor_mode else None
        ),
        command_watchdog_wall_s=timing["watchdog_wall_s"] if rotor_mode else None,
    )


def _messages(loop: Any) -> dict[str, Any]:
    """Messages received from Gazebo, lost, and put in order."""
    parts = loop.parts
    return dict(
        messages=dict(loop.counts),
        dropped=dict(parts.ingress.dropped),
        message_ordering=(
            parts.orderer.summary() if parts.orderer is not None else None
        ),
    )


def _sensors_and_vehicle(loop: Any, sensors: dict[str, Any]) -> dict[str, Any]:
    """What the sensor models and the vehicle's models did."""
    parts = loop.parts
    return dict(
        gps_dropout=sensors["gps_dropout"],
        accelerometer_vibration=sensors["accelerometer_vibration"],
        imu_errors=sensors["imu_errors"],
        gps_errors=sensors["gps_errors"],
        gps_multipath=sensors["gps_multipath"],
        imu_faults=sensors["imu_faults"],
        baro_errors=sensors["baro_errors"],
        magnetometer_errors=sensors["magnetometer_errors"],
        magnetic_anomalies=sensors["magnetic_anomalies"],
        optical_flow=sensors["optical_flow"],
        battery_monitor=sensors["battery_monitor"],
        powertrain=parts.powertrain.summary() if parts.powertrain.enabled else None,
        effect_toggles=parts.effects.summary() if parts.effects is not None else None,
        odometry_startup_corrections=parts.odometry_fix.corrected_samples,
        lidar_effects=sensors["lidar_effects"],
        payload=parts.payload.summary() if parts.payload is not None else None,
        mission=parts.mission.summary() if parts.mission.enabled else None,
        imu_temperature=sensors["imu_temperature"],
        airspeed=sensors["airspeed"],
        gps_receiver=sensors["gps_receiver"],
        imu_imperfections=sensors["imu_imperfections"],
        failsafe=parts.failsafe.summary() if parts.failsafe is not None else None,
        camera_effects=sensors["camera_effects"],
        moving_obstacles=_moving_obstacles(parts.moving),
        body_drag=parts.forces.summary(),
        takeoff=_takeoff(parts.takeoff),
    )


def _flight(loop: Any, sensors: dict[str, Any]) -> dict[str, Any]:
    """Times, collisions, final position, and warnings."""
    parts, settings = loop.parts, loop.settings
    return dict(
        sim_start=loop.first_time,
        sim_end=loop.last_time,
        collisions=loop.collisions,
        target=None if parts.rotor_mode else parts.args.target,
        wall_seconds=time.monotonic() - loop.started,
        loop_timing=loop.timing.summary(),
        lockstep=loop.stepper.summary() if loop.stepper is not None else None,
        final_position=loop.positions[-1].tolist() if loop.positions else None,
        left_ground_area_s=loop.left_ground_s,
        calibration_warnings=sensors["calibration_warnings"],
        sample_timing_warnings=sample_timing_warnings(settings),
        imu_startup_gyro_bias_rad_s=sensors["imu_startup_gyro_bias_rad_s"],
    )


def _race(loop: Any) -> dict[str, Any]:
    """The result of a drone race; no entry in other runs."""
    race = loop.parts.race
    return {} if race is None else dict(race=race.summary())


def _moving_obstacles(moving: Any | None) -> dict[str, float] | None:
    if moving is None:
        return None
    return dict(max_path_error_m=moving.max_path_error_m)


def _takeoff(takeoff: Any | None) -> dict[str, Any] | None:
    if takeoff is None:
        return None
    return dict(complete=takeoff.complete, complete_time_s=takeoff.complete_time_s)


def state_source(settings: dict[str, Any], stack: Any) -> str:
    """Whether the controller used the truth or an estimate."""
    if stack.estimate_source is None:
        return "simulator ground truth"
    source = f"estimate ({settings['algorithms']['estimator']})"
    parts = stack.estimate_source.parts
    if set(parts) == set(STATE_PARTS):
        return source
    return f"{source} for {', '.join(parts)}; simulator ground truth otherwise"


def algorithms_entry(settings: dict[str, Any], stack: Any) -> dict[str, Any]:
    """The estimator and controller plug-ins, and what they report."""
    algorithms = settings["algorithms"]
    estimator, controller = stack.estimator, stack.controller
    observers = stack.observers
    return dict(
        estimator=algorithms["estimator"] or None,
        **({"observers": observers.summary()} if observers is not None else {}),
        controller=algorithms["controller"] or "manual",
        **_control_smoothing(stack),
        estimator_summary=estimator.summary() if estimator is not None else None,
        **_data_ages(stack.estimate_source),
        controller_summary=(
            controller.summary()
            if controller is not None and hasattr(controller, "summary")
            else None
        ),
    )


def _data_ages(source: Any) -> dict[str, Any]:
    """How old the controller's data was; None when it flies on the truth."""
    if source is None:
        return dict(max_estimate_age_ms=None, estimate_age_ms=None, gyro_age_ms=None)
    return dict(
        max_estimate_age_ms=source.estimate_age.max_ms,
        estimate_age_ms=source.estimate_age.summary(),
        gyro_age_ms=source.gyro_age.summary(),
    )


def _control_smoothing(stack: Any) -> dict[str, Any]:
    """Filters of the controller's own readings; no entry without any."""
    source = stack.estimate_source
    filters = source.smoothing.summary() if source is not None else {}
    return dict(control_sensor_filters=filters) if filters else {}


def _esc(parts: Any) -> dict[str, Any] | None:
    telemetry = parts.pipeline.esc_telemetry
    if not (parts.esc.enabled or telemetry.enabled):
        return None
    return dict(command=parts.esc.summary(), telemetry=telemetry.summary())
