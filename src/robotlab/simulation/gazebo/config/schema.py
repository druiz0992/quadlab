"""Check every setting's type and sign against its default.

The type comes from the default in defaults.py. For example the default
``2.0`` accepts any number, ``True`` only true or false, and ``[0, 0, 0]``
three numbers. A default of ``None`` accepts null or a positive number.

The sign comes from the key:

- Plain numbers must be positive, unless the key is listed in
  ``NONNEGATIVE_SCALAR_KEYS`` (zero is also allowed) or
  ``SIGNED_SCALAR_KEYS`` (any sign).
- Lists of three numbers may have any sign, unless the key is listed in
  ``NONNEGATIVE_VECTOR_KEYS`` or ``POSITIVE_VECTOR_KEYS``.

Other lists have their own check in ``LIST_VALIDATORS``. To add a new kind
of list, write its check in entries.py and add one line to that table.
"""

from collections.abc import Callable
from typing import Any

from . import entries
from .defaults import FREE_FORM_KEYS
from .primitives import Settings, number, vector3

# Sections with their own check, called from loader.py.
SELF_VALIDATED_KEYS = {"ground_vehicle"}
# Settings that take a positive number or this word (the program then
# computes the number).
NUMBER_OR_WORD_KEYS = {"air_density_kg_m3": "site", "uere_m": "auto"}
SIGNED_SCALAR_KEYS = {
    "bias",
    "reference_temperature_c",
    "inclination_deg",
    "declination_deg",
    "offset_pa",
    "mount_yaw_deg",
    "timestamp_offset_s",
    "yaw_deg",
    "ambient_temperature_c",
    "calibration_c",
    "prop_wash_coefficient",
    "airspeed_coefficient",
    "k1",
    "k2",
    "k3",
    "p1",
    "p2",
    "current_offset_a",
    "offset_m",
    "vertical_min_angle_deg",
    "vertical_max_angle_deg",
}
NONNEGATIVE_SCALAR_KEYS = {
    "noise_stddev",
    "rotor_drag_coefficient",
    "rolling_moment_coefficient",
    "accel_std_mps2",
    "gyro_std_rad_s",
    "accel_bias_walk",
    "gyro_bias_walk",
    "probability",
    "seed",
    "gust_amplitude_fraction",
    "random_seed",
    "random_speed_std_mps",
    "random_direction_std_deg",
    "steering_noise_std_rad",
    "flip_duration_s",
    "impact_window_s",
    "below_ground_margin_m",
    "touchdown_gap_s",
    "max_dropped_messages",
    "startup_gyro_calibration_s",
    "noise_std_pa",
    "time_constant_s",
    "white_horizontal_std_mps",
    "white_vertical_std_mps",
    "correlated_std_mps",
    "satellite_variation",
    "multipath_satellite_loss",
    "sample_drop_probability",
    "timestamp_jitter_s",
    "resolution_steps",
    "mass_fraction_std",
    "inertia_fraction_std",
    "rotor_thrust_fraction_std",
    "rotor_moment_fraction_std",
    "motor_time_constant_fraction_std",
    "imu_mount_rotation_std_deg",
    "jitter_s",
    "reorder_window_s",
    "evaluation_start_s",
    "step_time_s",
    "dwell_s",
    "beam_divergence_rad",
    "lidar_clutter_per_m",
    "resistance_coefficient_per_c",
    "capacity_coefficient_per_c",
    "warmup_rise_c",
    "swing_damping",
    "battery_drain_fraction",
    "noise_std_m",
    "noise_per_m",
    "dropout_probability",
    "far_dropout_exponent",
    "scan_time_s",
    "exposure_time_s",
    "rolling_shutter_readout_s",
    "latency_s",
    "max_gain",
    "thrust_loss",
    "fluctuation_std",
    "motor_stop_rotor",
    "damaged_rotor",
    "damaged_thrust_fraction",
    "voltage_noise_std_v",
    "current_noise_std_a",
    "real_time_factor",
    "noise_std_rad_s",
    "avionics_power_w",
    "drift_std_m",
    "white_std_m",
    "state_latency_s",
    "command_latency_s",
    "horizontal_std_m",
    "vertical_std_m",
    "white_horizontal_std_m",
    "white_vertical_std_m",
    "onset_rate_hz",
}
NONNEGATIVE_VECTOR_KEYS = {
    "noise_stddev",
    "accel_amplitude_mps2",
    "random_std_mps2",
    "intensity_mps",
    "white_std_ut",
    "drag_area_m2",
    "center_of_mass_std_m",
    "accel_bias_instability_mps2",
    "drift_std_ut",
    "gyro_bias_instability_rad_s",
    "accel_noise_density_mps2_per_sqrt_hz",
    "accel_bias_random_walk_mps2_per_sqrt_s",
    "accel_turn_on_bias_std_mps2",
    "gyro_noise_density_rad_s_per_sqrt_hz",
    "gyro_bias_random_walk_rad_s_per_sqrt_s",
    "gyro_turn_on_bias_std_rad_s",
}
POSITIVE_VECTOR_KEYS = {
    "body_size_m",
    "body_inertia_kg_m2",
    "attitude_gain",
    "angular_rate_gain",
    "velocity_gain",
    "max_acceleration_mps2",
    "gps_std_m",
    "length_scale_m",
    "size_m",
}
INTEGER_KEYS = {
    "schema_version",
    "width",
    "height",
    "samples",
    "seed",
    "random_seed",
    "cells",
    "vertical_samples",
    "motor_stop_rotor",
    "damaged_rotor",
    "laps",
    "resolution_steps",
    "satellites",
    "satellite_variation",
    "multipath_satellite_loss",
    "counts_per_revolution",
}
MATRIX_KEYS = {
    "accel_correction",
    "gyro_g_sensitivity",
    "soft_iron",
    "soft_iron_correction",
    "accel_cross_coupling",
    "gyro_cross_coupling",
    "gyro_g_sensitivity_rad_s_per_mps2",
}

ListValidator = Callable[[Any, str], None]
LIST_VALIDATORS: dict[str, ListValidator] = {
    "length_schedule": entries.validate_length_schedule,
    "schedule": entries.validate_wind_schedule,
    **dict.fromkeys(MATRIX_KEYS, entries.validate_matrix3),
    "rotor_thrust_scale": entries.validate_rotor_scales,
    "rotor_moment_scale": entries.validate_rotor_scales,
    "rotors": entries.validate_rotors,
    "dipoles": entries.validate_dipoles,
    "observers": entries.validate_observers,
    "waypoints_m": entries.validate_points,
    "zones": entries.validate_zones,
    "outages_s": entries.validate_outages,
}
# Two settings are called ``events``, so these are found by their full name.
LIST_VALIDATORS_BY_NAME: dict[str, ListValidator] = {
    "config.algorithms.control_estimate_parts": entries.validate_estimate_parts,
    "config.algorithms.sensor_filters.estimator": entries.validate_sensor_filters,
    "config.algorithms.sensor_filters.control": entries.validate_control_filters,
    "config.race.opponents": entries.validate_race_opponents,
    "config.motors.faults.events": entries.validate_motor_fault_events,
    "config.sensors.imu.faults.events": entries.validate_imu_fault_events,
}


def validate_tree(value: Settings, template: Settings, path: str = "config") -> None:
    """Check ``value`` and its nested sections against the defaults.

    ``template`` holds the defaults and ``path`` the name used in messages,
    such as ``config.wind``. Every key of ``template`` must be present
    (``merge`` ensures it). Raises ValueError at the first problem.
    """
    for key, default in template.items():
        if key in FREE_FORM_KEYS or key in SELF_VALIDATED_KEYS:
            continue
        item, name = value[key], f"{path}.{key}"
        if key in NUMBER_OR_WORD_KEYS:
            if item != NUMBER_OR_WORD_KEYS[key]:
                number(item, name, positive=True)
        elif isinstance(default, dict):
            validate_tree(item, default, name)
        else:
            _validate_value(key, item, default, name)


def _validate_value(key: str, item: Any, default: Any, name: str) -> None:
    """Check one setting that is not a section."""
    # bool before number: in Python, True is also an int.
    if isinstance(default, str):
        if not isinstance(item, str):
            raise ValueError(f"{name} must be a string")
    elif isinstance(default, bool):
        if type(item) is not bool:
            raise ValueError(f"{name} must be boolean")
    elif default is None:
        if item is not None:
            number(item, name, positive=True)
    elif isinstance(default, list):
        _validate_list(key, item, name)
    else:
        _validate_scalar(key, item, name)


def _validate_list(key: str, item: Any, name: str) -> None:
    """Use the list's own check, or else expect three numbers."""
    validator = LIST_VALIDATORS_BY_NAME.get(name) or LIST_VALIDATORS.get(key)
    if validator is not None:
        validator(item, name)
        return
    vector3(
        item,
        name,
        positive=key in POSITIVE_VECTOR_KEYS,
        nonnegative=key in NONNEGATIVE_VECTOR_KEYS,
    )


def _validate_scalar(key: str, item: Any, name: str) -> None:
    """Check one number's sign and, for ``INTEGER_KEYS``, that it is whole."""
    nonnegative = key in NONNEGATIVE_SCALAR_KEYS
    positive = not nonnegative and key not in SIGNED_SCALAR_KEYS
    number(item, name, positive=positive, nonnegative=nonnegative)
    if key in INTEGER_KEYS and type(item) is not int:
        raise ValueError(f"{name} must be an integer")
