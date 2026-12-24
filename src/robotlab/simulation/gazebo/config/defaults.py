"""Default value of every drone and wheeled-robot setting.

``DEFAULTS`` is also the list of allowed settings: a key that is not here is
rejected, and a value must have the same type as its default. To add a
setting, add it here with its default. If zero or a negative number is
allowed, also list the key in schema.py.

Noise settings: ``bias`` is a constant offset, ``noise_stddev`` is the
standard deviation of each sample (not a noise density).
"""

from typing import Any

from ...wheeled.config import GROUND_VEHICLE_DEFAULTS

# Height of the generated world's origin above sea level
# (spherical_coordinates). GPS altitude, barometric altitude, and the "site"
# air density all use this sea-level datum.
WORLD_ELEVATION_M = 650.0

# Options passed as they are to a plug-in, which checks them itself. A file
# replaces the whole object instead of merging it.
FREE_FORM_KEYS = {"estimator_options", "controller_options", "coefficients"}


def noise(vector: bool = False) -> dict[str, Any]:
    """No-noise settings for one value, or for x, y, z when ``vector``."""
    return {
        "bias": [0.0] * 3 if vector else 0.0,
        "noise_stddev": [0.0] * 3 if vector else 0.0,
    }


def stream_timing() -> dict[str, float]:
    """Per-stream delivery timing (sensors/bus/__init__.py), ideal by default."""
    return {"latency_s": 0.0, "jitter_s": 0.0, "timestamp_offset_s": 0.0}


def mount(
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, list[float]]:
    """Sensor pose on the body: ``position`` in metres, no rotation."""
    return {"position_m": list(position), "rotation_deg": [0.0, 0.0, 0.0]}


def down_mount() -> dict[str, list[float]]:
    """Just below the body (half height 0.06 m), +x optical axis pointing down."""
    return {"position_m": [0.0, 0.0, -0.07], "rotation_deg": [0.0, 90.0, 0.0]}


DEFAULTS: dict[str, Any] = {
    "schema_version": 1,
    # Vehicle family: multirotor (the sections below) or a wheeled robot
    # (rover, car, tractor: ``ground_vehicle``); see simulation/wheeled/.
    "robot": {"kind": "multirotor"},
    "ground_vehicle": GROUND_VEHICLE_DEFAULTS,
    "vehicle": {
        "body_mass_kg": 1.5,
        "rotor_mass_kg": 0.01,
        "body_inertia_kg_m2": [0.03, 0.03, 0.05],
        "rotor_inertia_kg_m2": 0.00001,
        "body_size_m": [0.48, 0.48, 0.12],
        "arm_offset_m": 0.2,
        "rotor_height_m": 0.08,  # rotor plane above the body origin
        "propeller_diameter_m": 0.25,  # visuals and ground effect
        # General rotor layout: [{"position_m", "direction" (ccw/cw), "axis"}].
        # Empty: four vertical rotors in an X at ±arm_offset_m, rotor_height_m.
        "rotors": [],
        # Centre of mass relative to the body origin (geometric centre, where
        # odometry is reported and the controller assumes the mass to be).
        "center_of_mass_offset_m": [0.0, 0.0, 0.0],
    },
    "motors": {
        "thrust_coefficient_n_s2": 8.55e-6,
        "reaction_moment_ratio_m": 0.016,
        "max_speed_rad_s": 1000.0,
        "max_thrust_n": None,
        "time_constant_up_s": 0.02,
        "time_constant_down_s": 0.03,
        "rotor_drag_coefficient": 8e-5,
        "rolling_moment_coefficient": 1e-6,
        # Per-rotor manufacturing spread: true thrust coefficient and reaction
        # moment ratio are the nominal values times these (the controller and
        # thrust-to-speed conversion keep using the nominal values).
        "rotor_thrust_scale": [],
        "rotor_moment_scale": [],
        # Figure of merit of non-vertical (pusher) propellers for the
        # momentum-theory power model; see simulation/powertrain.py.
        "forward_figure_of_merit": 0.8,
        # ESC command path and telemetry; see simulation/esc.py and
        # sensors/esc_telemetry.py. null rate / 0 steps: ideal.
        "esc": {
            "update_rate_hz": None,
            "resolution_steps": 0,
            "telemetry": {
                "enabled": False,
                "rate_hz": 100.0,
                "noise_std_rad_s": 0.0,
                "seed": 0,
            },
        },
        # Scheduled motor/propeller failures; see simulation/motor_faults.py.
        "faults": {"events": []},
    },
    "sensors": {
        "imu": {
            "mount": mount(),
            "enabled": True,
            "rate_hz": 200.0,
            "acceleration_mps2": noise(True),
            "angular_rate_rad_s": noise(True),
            "vibration": {
                "enabled": False,
                "frequency_hz": 60.0,
                "accel_amplitude_mps2": [0.0, 0.0, 0.0],
                "phase_deg": [0.0, 0.0, 0.0],
                "random_std_mps2": [0.0, 0.0, 0.0],
                "random_correlation_s": 0.01,
                "clip_limit_mps2": None,
                "seed": 0,
            },
            # Seeded Allan-variance-style errors; see sensors/imu/errors.py.
            "error_model": {
                "enabled": False,
                "seed": 0,
                "accel_noise_density_mps2_per_sqrt_hz": [0.0, 0.0, 0.0],
                "accel_bias_random_walk_mps2_per_sqrt_s": [0.0, 0.0, 0.0],
                "accel_turn_on_bias_std_mps2": [0.0, 0.0, 0.0],
                "gyro_noise_density_rad_s_per_sqrt_hz": [0.0, 0.0, 0.0],
                "gyro_bias_random_walk_rad_s_per_sqrt_s": [0.0, 0.0, 0.0],
                "gyro_turn_on_bias_std_rad_s": [0.0, 0.0, 0.0],
            },
            # Self-heating and bias drift with temperature; see
            # sensors/imu/temperature.py. Ambient comes from environment.
            "temperature": {
                "enabled": False,
                "warmup_rise_c": 10.0,
                "warmup_time_constant_s": 120.0,
                "calibration_c": 25.0,
                "accel_bias_per_c": [0.0, 0.0, 0.0],
                "gyro_bias_per_c": [0.0, 0.0, 0.0],
            },
            # Scale factor, cross-coupling, g-sensitivity, bias instability,
            # saturation, sample drops/outages, timestamp jitter; see
            # sensors/imu/imperfections.py.
            "imperfections": {
                "enabled": False,
                "seed": 0,
                "accel_scale_factor": [0.0, 0.0, 0.0],
                "gyro_scale_factor": [0.0, 0.0, 0.0],
                "accel_cross_coupling": [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                "gyro_cross_coupling": [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                "gyro_g_sensitivity_rad_s_per_mps2": [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                "accel_bias_instability_mps2": [0.0, 0.0, 0.0],
                "gyro_bias_instability_rad_s": [0.0, 0.0, 0.0],
                "bias_instability_correlation_s": 100.0,
                "accel_range_mps2": None,
                "gyro_range_rad_s": None,
                "sample_drop_probability": 0.0,
                "outages_s": [],
                "timestamp_jitter_s": 0.0,
            },
            # Calibration the autopilot applies (not truth); produced by
            # `robotlab-imucal`. See estimation/imu_calibration.py.
            "calibration": {
                "enabled": False,
                "accel_offset_mps2": [0.0, 0.0, 0.0],
                "accel_correction": [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "accel_temperature_mps2_per_c": [0.0, 0.0, 0.0],
                "gyro_offset_rad_s": [0.0, 0.0, 0.0],
                "gyro_g_sensitivity": [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                "gyro_temperature_rad_s_per_c": [0.0, 0.0, 0.0],
                "reference_temperature_c": 25.0,
                # Average the gyro this long after power-up (vehicle still on
                # the ground; take-off waits). 0: off.
                "startup_gyro_calibration_s": 0.0,
                # Remaining bias uncertainty after this calibration, for
                # filters' initial bias covariance (1-σ); null: filter default.
                "filter_accel_bias_std_mps2": None,
                "filter_gyro_bias_std_rad_s": None,
                # Settings the calibration was made for (sensor_fingerprint).
                "fingerprint": "",
            },
            # Scheduled malfunctions; see sensors/imu/faults.py.
            "faults": {"seed": 0, "events": []},
        },
        "gps": {
            "mount": mount(),
            "enabled": True,
            "rate_hz": 10.0,
            # zones: world boxes where every fix is lost (GPS blockout).
            "dropout": {"probability": 0.0, "seed": 0, "outages_s": [], "zones": []},
            # Position-jump episodes; see sensors/gnss/multipath.py.
            "multipath": {
                "enabled": False,
                "seed": 0,
                "zones": [],
                "onset_rate_hz": 0.0,
                "duration_s": 3.0,
                "horizontal_std_m": 0.0,
                "vertical_std_m": 0.0,
            },
            # Seeded time-correlated ENU position error; see sensors/gnss/errors.py.
            "error_model": {
                "enabled": False,
                "seed": 0,
                "horizontal_std_m": 0.0,
                "vertical_std_m": 0.0,
                "correlation_time_s": 60.0,
                "white_horizontal_std_m": 0.0,
                "white_vertical_std_m": 0.0,
            },
            "horizontal_position_m": noise(),
            "vertical_position_m": noise(),
            "horizontal_velocity_mps": noise(),
            "vertical_velocity_mps": noise(),
            # Receiver models; see sensors/gnss/receiver.py.
            "velocity_error": {
                "enabled": False,
                "seed": 0,
                "white_horizontal_std_mps": 0.0,
                "white_vertical_std_mps": 0.0,
                "correlated_std_mps": 0.0,
                "correlation_time_s": 10.0,
            },
            "receiver": {
                "seed": 0,
                "satellites": 14,
                "satellite_variation": 2,
                "multipath_satellite_loss": 5,
                "hdop": 0.9,
                # "auto": reported accuracy follows the configured GPS error.
                "uere_m": "auto",
                "min_accuracy_m": 0.05,
                "speed_accuracy_mps": 0.1,
            },
            "rtk": {
                "enabled": False,
                "seed": 0,
                "convergence_s": 30.0,
                "float_std_m": 0.3,
                "fixed_std_m": 0.015,
                "fixed_vertical_std_m": 0.03,
            },
            "heading": {
                "enabled": False,
                "seed": 0,
                "noise_std_deg": 0.3,
                "mount_yaw_deg": 0.0,
            },
        },
        "contacts": {"enabled": True, "rate_hz": 100.0},
        # Barometer (Gazebo air-pressure sensor); see sensors/barometer.py.
        "baro": {
            "mount": mount(),
            "enabled": False,
            "rate_hz": 50.0,
            "pressure_pa": noise(),  # Gazebo native Gaussian noise, in Pa
            "error_model": {
                "enabled": False,
                "seed": 0,
                "offset_m": 0.0,
                "drift_std_m": 0.0,
                "drift_correlation_time_s": 300.0,
                "white_std_m": 0.0,
                # Static-port airflow errors: coefficient · v² / 2g metres for
                # rotor downwash (rotor-thrust mode) and horizontal airspeed.
                "prop_wash_coefficient": 0.0,
                "airspeed_coefficient": 0.0,
            },
        },
        "camera": {
            "mount": mount((0.3, 0.0, 0.1)),
            "enabled": False,
            "rate_hz": 10.0,
            "width": 320,
            "height": 240,
            "horizontal_fov_rad": 1.047,
            "near_m": 0.1,
            "far_m": 100.0,
            "intensity": noise(),
            # pinhole, or a Gazebo wide-angle projection (fisheye, FOV up to 2π);
            # Brown–Conrady coefficients are applied in Python (camera_effects.py).
            "lens": {
                "type": "pinhole",
                "k1": 0.0,
                "k2": 0.0,
                "k3": 0.0,
                "p1": 0.0,
                "p2": 0.0,
            },
            "exposure_time_s": 0.0,  # motion blur
            "rolling_shutter_readout_s": 0.0,
            "latency_s": 0.0,  # frames delivered late (simulation time)
        },
        "lidar": {
            "mount": mount((0.0, 0.0, 0.2)),
            "enabled": False,
            "rate_hz": 10.0,
            "samples": 360,
            # More than one vertical sample makes a multi-channel 3D lidar.
            "vertical_samples": 1,
            "vertical_min_angle_deg": 0.0,
            "vertical_max_angle_deg": 0.0,
            "min_range_m": 0.15,
            "max_range_m": 50.0,
            "range_m": noise(),
            # Range noise, dropouts, motion distortion; see sensors/imaging/lidar_effects.py.
            "effects": {
                "seed": 0,
                "noise_std_m": 0.0,
                "noise_per_m": 0.0,
                "dropout_probability": 0.0,
                "far_dropout_exponent": 0.0,
                "scan_time_s": 0.0,
                # Mixed-pixel ghosts at depth edges; see sensors/imaging/lidar_returns.py.
                "beam_divergence_rad": 0.0,
                # Surfaces closer than this merge into one (ghost) return;
                # null: always merge. Farther ones become separate returns.
                "range_resolution_m": None,
                # Which returns per beam: first, last, strongest, or dual
                # (first + strongest).
                "return_mode": "first",
                "edge_min_jump_m": 0.3,
                # Drop returns too weak to detect (reflectivity, range, weather):
                # detection limit is reference_range_m at reference_reflectivity.
                "detection": {
                    "enabled": False,
                    "reference_range_m": 40.0,
                    "reference_reflectivity": 0.1,
                    # Surfaces without a scene reflectivity (Gazebo retro 0).
                    "default_reflectivity": 0.5,
                },
            },
        },
        # Gazebo magnetometer; see sensors/magnetometer/errors.py. Field in µT.
        "magnetometer": {
            "mount": mount(),
            "enabled": False,
            "rate_hz": 50.0,
            "field_ut": noise(True),  # Gazebo native Gaussian noise, µT
            "error_model": {
                "enabled": False,
                "seed": 0,
                "hard_iron_ut": [0.0, 0.0, 0.0],
                "soft_iron": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "motor_interference_ut_per_n": [0.0, 0.0, 0.0],
                "current_interference_ut_per_a": [0.0, 0.0, 0.0],
                "drift_std_ut": [0.0, 0.0, 0.0],
                "drift_correlation_s": 300.0,
                "white_std_ut": [0.0, 0.0, 0.0],
            },
            # Point-dipole anomalies (structures, pipes); see
            # sensors/magnetometer/anomalies.py. Scene obstacles may add their own.
            "dipoles": [],
            # Calibration the autopilot applies and filters use (not truth);
            # produced by `robotlab-magcal`. See
            # estimation/magnetometer_calibration.py. Local field: Gazebo's
            # table for the default site (as a geomagnetic model would give).
            "calibration": {
                "enabled": False,
                "hard_iron_offset_ut": [0.0, 0.0, 0.0],
                "soft_iron_correction": [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                "current_compensation_ut_per_a": [0.0, 0.0, 0.0],
                "thrust_compensation_ut_per_n": [0.0, 0.0, 0.0],
                "field_strength_ut": 45.1,
                "inclination_deg": 55.4,
                "declination_deg": 0.0,
                "field_tolerance_ut": 5.0,
                "heading_std_deg": 3.0,
                "fingerprint": "",
            },
        },
        # Downward single-ray Gazebo lidar (requires rendering).
        # Synthetic pitot-static airspeed along body +x; see sensors/airspeed.py.
        "airspeed": {
            "enabled": False,
            "rate_hz": 50.0,
            "scale": 1.0,
            "offset_pa": 0.0,
            "noise_std_pa": 0.0,
            "seed": 0,
            "outages_s": [],  # blockage intervals [start, end]
        },
        "rangefinder": {
            "mount": down_mount(),
            "enabled": False,
            "rate_hz": 20.0,
            "min_range_m": 0.1,
            "max_range_m": 12.0,
            "range_m": noise(),
        },
        # Power module on the simulated pack; see sensors/battery_monitor.py.
        "battery_monitor": {
            "enabled": False,
            "rate_hz": 10.0,
            "seed": 0,
            "voltage_noise_std_v": 0.0,
            "current_noise_std_a": 0.0,
            "current_offset_a": 0.0,
        },
        # Wheeled robots: incremental wheel encoders and steering-angle
        # sensors; see sensors/wheel_encoders.py (multirotors: unused).
        "wheel_encoders": {
            "enabled": False,
            "rate_hz": 100.0,
            "counts_per_revolution": 1024,
            "steering_noise_std_rad": 0.0,
            "seed": 0,
        },
        # Synthetic flow over flat ground; see sensors/optical_flow.py.
        "optical_flow": {
            "mount": down_mount(),
            "enabled": False,
            "rate_hz": 50.0,
            "seed": 0,
            "min_distance_m": 0.08,
            "max_distance_m": 8.0,
            "max_rate_rad_s": 7.0,
            "noise_std_rad_s": 0.0,
        },
    },
    "wind": {
        "enabled": False,
        "velocity_enu_mps": [0.0, 0.0, 0.0],
        "force_scale_per_s": 0.1,
        "rise_time_s": 1.0,
        "gust_amplitude_fraction": 0.0,
        "gust_period_s": 10.0,
        "random_seed": 0,
        "random_update_period_s": 0.5,
        "random_speed_std_mps": 0.0,
        "random_direction_std_deg": 0.0,
        "schedule": [],
        # Apply WindEffects linear drag relative to still air when wind is
        # disabled (with wind enabled, drag relative to the air already applies).
        "still_air_drag": False,
        # Dryden-style turbulence; see simulation/aerodynamics.py.
        "turbulence": {
            "enabled": False,
            "seed": 0,
            "intensity_mps": [0.0, 0.0, 0.0],
            "length_scale_m": [20.0, 20.0, 5.0],
            "update_period_s": 0.05,
            "min_advection_speed_mps": 1.0,
        },
    },
    # Payload hanging below the body, droppable and re-attachable; see
    # simulation/gazebo/payload.py. The controller does not know its mass.
    "payload": {
        "enabled": False,
        "mass_kg": 0.3,
        "size_m": [0.12, 0.12, 0.08],
        "offset_m": [0.0, 0.0, -0.12],  # payload centre from body origin
        "drop_s": None,  # scheduled drop time (s), or null
        "pickup_radius_m": 0.3,
        # Swinging payload on a winch cable (spherical pendulum of variable
        # length); offset_m is then unused. See simulation/gazebo/payload.py.
        "tether": {
            "enabled": False,
            "anchor_m": [0.0, 0.0, -0.07],  # winch point below the body
            "initial_length_m": 1.0,
            "max_length_m": 3.0,
            "winch_speed_mps": 0.5,
            "swing_damping": 0.0005,  # ball-joint damping, N·m·s/rad
            "length_schedule": [],  # [{"time_s", "length_m"}, ...]
        },
    },
    # Low-battery failsafe (rotor-thrust mode); see experiments/multirotor/failsafe.py.
    "failsafe": {
        "low_battery": {
            "enabled": False,
            "action": "land",  # warn | land | return_and_land
            "warn_remaining_pct": 30.0,
            "land_remaining_pct": 15.0,
            "critical_cell_voltage_v": 3.3,  # land immediately below this
            "descent_mps": 0.5,
            "return_speed_mps": 3.0,
            "home_radius_m": 1.0,
            "touchdown_height_m": 0.05,  # body bottom above ground
            "touchdown_speed_mps": 0.1,
            "touchdown_hold_s": 0.5,
        }
    },
    # Shared environment: ambient temperature for battery and IMU models.
    "environment": {
        "ambient_temperature_c": 25.0,
        # Rain, dust, fog for the lidar; see sensors/imaging/lidar_returns.py.
        "weather": {
            "visibility_m": None,  # null: clear air
            "lidar_clutter_per_m": 0.0,  # false returns per beam per metre
            "lidar_clutter_max_range_m": 10.0,
            "lidar_clutter_reflectivity": 0.05,
        },
    },
    # LiPo pack limiting motor speed (rotor-thrust mode); see simulation/battery.py.
    "battery": {
        "enabled": False,
        "cells": 4,
        "capacity_mah": 5000.0,
        "internal_resistance_ohm": 0.02,
        "initial_soc": 1.0,
        "infinite": False,  # charge never drops; voltage still sags under load
        # Pack temperature: I²R heating, cooling to ambient, cold raises
        # resistance and lowers capacity; see simulation/battery.py.
        "thermal": {
            "enabled": False,
            "heat_capacity_j_per_k": 300.0,
            "cooling_w_per_k": 1.5,
            "resistance_coefficient_per_c": 0.028,
            "capacity_coefficient_per_c": 0.006,
        },
        "powertrain_efficiency": 0.7,
        "avionics_power_w": 5.0,
    },
    # Effects applied to motor speeds (rotor-thrust mode); see simulation/powertrain.py.
    # Wing, tail, and control surfaces (rotor-thrust mode); see
    # simulation/fixed_wing.py. Defaults: Aerosonde geometry; `coefficients`
    # overrides individual DEFAULT_COEFFICIENTS entries.
    "fixed_wing": {
        "enabled": False,
        "wing_area_m2": 0.55,
        "wingspan_m": 2.8956,
        "chord_m": 0.18994,
        "oswald_efficiency": 0.9,
        "aero_center_m": [0.0, 0.0, 0.0],
        "stall_sharpness": 50.0,
        "stall_alpha_rad": 0.47,
        "coefficients": {},
        "servos": {
            "max_deflection_rad": 0.44,
            "rate_limit_rad_s": 6.0,
            "time_constant_s": 0.03,
        },
    },
    "aerodynamics": {
        "air_density_kg_m3": "site",
        # Uses vehicle.propeller_diameter_m and vehicle.rotor_height_m.
        "ground_effect": {"enabled": False},
        # Quadratic drag via Gazebo ApplyLinkWrench; Cd·A per body axis (m²).
        "body_drag": {"enabled": False, "drag_area_m2": [0.012, 0.012, 0.03]},
        # Rotor thrust effects (rotor-thrust mode); see simulation/aerodynamics.py.
        "translational_lift": {"enabled": False, "max_gain": 0.15},
        "vortex_ring": {
            "enabled": False,
            "thrust_loss": 0.3,
            "fluctuation_std": 0.1,
            "seed": 0,
        },
    },
    "ekf": {
        "initial_position_m": [0.0, 0.0, 0.0],
        "initial_velocity_mps": [0.0, 0.0, 0.0],
        "initial_rotation_deg": [0.0, 0.0, 0.0],
        "initial_accel_bias_mps2": [0.0, 0.0, 0.0],
        "initial_gyro_bias_rad_s": [0.0, 0.0, 0.0],
        "initial_position_std_m": 5.0,
        "initial_velocity_std_mps": 1.0,
        "initial_attitude_std_deg": 10.0,
        "initial_accel_bias_std_mps2": 0.2,
        "initial_gyro_bias_std_rad_s": 0.02,
        "accel_std_mps2": 0.08,
        "gyro_std_rad_s": 0.003,
        "accel_bias_walk": 0.001,
        "gyro_bias_walk": 0.0001,
        "gps_std_m": [0.5, 0.5, 0.8],
        "gps_gate_squared": 25.0,
        # First time-aligned GPS fix sets the position (and its covariance).
        "initialize_position_from_gps": True,
        # GPS covariance from the fix's own GpsStatus accuracies when present.
        "use_receiver_gps_accuracy": True,
    },
    "control": {
        "publish_rate_hz": 50.0,
        "command_lifetime_sim_s": 0.1,
        "watchdog_wall_s": 1.0,
        "odometry_rate_hz": 50.0,
        # Rotor-thrust controller timing; see control/timing.py.
        "control_rate_hz": 50.0,
        "position_rate_hz": None,  # null: run the position loop every tick
        "state_latency_s": 0.0,
        "command_latency_s": 0.0,
        "publish_on_send": False,
    },
    "controller": {
        "position_gain": 1.2,
        "velocity_gain": 2.2,
        "attitude_gain": [1.8, 1.8, 0.8],
        "angular_rate_gain": [0.35, 0.35, 0.25],
        "max_acceleration_mps2": 2.0,
        "max_position_error_m": 1.5,
        "min_altitude_m": 0.4,
    },
    "velocity_controller": {
        "velocity_gain": [3.0, 3.0, 4.0],
        "attitude_gain": [2.0, 2.0, 0.15],
        "angular_rate_gain": [0.4, 0.4, 0.18],
        "max_acceleration_mps2": [2.0, 2.0, 2.0],
    },
    # What keys 1-9 and 0 do during keyboard flight; see experiments/multirotor/effect_toggles.py.
    "keyboard_effects": {
        "motor_stop_rotor": 0,
        "damaged_rotor": 1,
        "damaged_thrust_fraction": 0.7,
        "gps_multipath_offset_enu_m": [4.0, -3.0, 2.0],
        "gyro_bias_step_rad_s": [0.0, 0.0, 0.02],
        # Key 7: object circling the drone's position at the key press.
        "flying_object_size_m": [0.5, 0.5, 0.3],
        "flying_object_radius_m": 3.0,
        "flying_object_speed_mps": 2.0,
        # Keys 9 (drain) and 0 (refill to full); state-of-charge fraction per press.
        "battery_drain_fraction": 0.1,
        # Keys [ (colder) and ] (warmer): ambient change per press, °C. The
        # battery pack and IMU die jump by the same amount.
        "ambient_step_c": 10.0,
    },
    # Per-run model mismatch: the simulated ("true") vehicle differs from the
    # nominal one the algorithms know; see simulation/randomization.py.
    # Fractions and angles are 1-σ; draws are truncated at 3σ.
    "randomization": {
        "enabled": False,
        "seed": 0,
        "mass_fraction_std": 0.0,
        "inertia_fraction_std": 0.0,
        "center_of_mass_std_m": [0.0, 0.0, 0.0],
        "rotor_thrust_fraction_std": 0.0,
        "rotor_moment_fraction_std": 0.0,
        "motor_time_constant_fraction_std": 0.0,
        "imu_mount_rotation_std_deg": 0.0,
    },
    # Estimator/controller plug-ins and what the controller flies on; see
    # experiments/harness/algorithms.py. Names: "" (none / built-in controller), a
    # built-in name, or "package.module:Class".
    "algorithms": {
        "estimator": "",
        "estimator_options": {},
        "controller": "",
        "controller_options": {},
        "control_state_source": "truth",  # truth | estimate
        # With "estimate": which parts of the state come from it. The others
        # stay true, for example to test an attitude filter on its own.
        "control_estimate_parts": ["position", "velocity", "attitude", "body_rates"],
        # Smoothing of readings before use (estimation/smoothing.py): lists of
        # {"sensor", "filter", "options"} for the estimator and the controller.
        "sensor_filters": {"estimator": [], "control": []},
        "max_estimate_age_s": 0.1,
        # Extra estimators run beside "estimator" on the same deliveries and
        # scored the same way, never driving control: a list of {"name",
        # "estimator", "estimator_options", "sensor_filters"}; see experiments/harness/observers.py.
        "observers": [],
        # Scoring against truth (evaluation/), after initial convergence.
        "evaluation_rate_hz": 50.0,
        "evaluation_start_s": 2.0,
        # Record bus deliveries and truth for robotlab-replay:
        # off | light (all but camera/lidar) | all; see experiments/harness/replay_log.py.
        "record_bus": "off",
    },
    # Run health verdict thresholds (summary.json.health); see
    # evaluation/health.py. Evaluation only: never affects the flight.
    "health": {
        "flip_tilt_deg": 90.0,
        "flip_duration_s": 0.5,
        "hard_impact_speed_mps": 2.0,
        "impact_window_s": 0.1,
        "below_ground_margin_m": 0.1,
        "touchdown_gap_s": 0.5,
        "saturated_fraction": 0.5,
        "max_dropped_messages": 0,
        "no_liftoff_s": 1.0,
        "no_liftoff_thrust_ratio": 1.2,
        "tracking_lost_m": 2.0,
        "tracking_lost_s": 3.0,
    },
    # Delivery of processed measurements to algorithms; see sensors/bus/__init__.py.
    "sensor_timing": {
        "seed": 0,
        "reorder_window_s": 0.0,
        "imu": stream_timing(),
        "gps": stream_timing(),
        "gps_heading": stream_timing(),
        "baro": stream_timing(),
        "magnetometer": stream_timing(),
        "rangefinder": stream_timing(),
        "optical_flow": stream_timing(),
        "battery_monitor": stream_timing(),
        "airspeed": stream_timing(),
        "esc": stream_timing(),
        "lidar": stream_timing(),
        "camera": stream_timing(),
        "wheel_encoders": stream_timing(),
    },
    # Reference trajectory for rotor-thrust missions; see control/references.py.
    # Each type uses a subset of the keys. Mission time starts at the first
    # state, or when take-off completes after a ground start.
    "mission": {
        "type": "none",
        "center_m": [0.0, 0.0, 1.0],
        "yaw_deg": 0.0,
        "yaw_mode": "fixed",
        "step_m": [1.0, 0.0, 0.0],
        "step_time_s": 2.0,
        "waypoints_m": [],
        "speed_mps": 1.0,
        "dwell_s": 1.0,
        "laps": 1,
        "yaw_rate_dps": 45.0,
        "radius_m": 2.0,
        "axis": "x",
        "amplitude_m": 0.5,
        "frequency_start_hz": 0.1,
        "frequency_end_hz": 1.0,
        "duration_s": 30.0,
        "pulse_s": 2.0,
    },
    # Drone race; only used in scenes with gates (scene key ``race``).
    "race": {
        "laps": 3,
        # The race starts when your drone has moved this far (m).
        "start_distance_m": 0.5,
        # Position messages of each opponent (Hz); must divide
        # control.odometry_rate_hz.
        "opponent_rate_hz": 50.0,
        # Each: name, speed_mps, corner_accel_mps2, lateral_offset_m, color.
        "opponents": [],
    },
    "pilot": {
        "forward_mps": 1.0,
        "yaw_rate_rad_s": 0.7,
        "climb_mps": 0.6,
        # Automatic take-off when simulation.start_on_ground (rotor-thrust mode).
        "takeoff_altitude_m": 1.0,
        "takeoff_climb_mps": 0.5,
    },
    "simulation": {
        "step_s": 0.002,
        # Real-time pacing; in lockstep a speed cap, where 0 = as fast as possible.
        "real_time_factor": 1.0,
        # Python advances a paused Gazebo per odometry period; see
        # simulation/gazebo/stepping.py.
        "lockstep": False,
        # How Gazebo waits for Python in lockstep: auto | plugin | service;
        # see simulation/gazebo/plugins.py.
        "lockstep_barrier": "auto",
        "spawn_position_m": [0.0, 0.0, 1.0],
        # Rest on the ground at spawn x, y (z ignored) and take off automatically.
        "start_on_ground": False,
    },
}
