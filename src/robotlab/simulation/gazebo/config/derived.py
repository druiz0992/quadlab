"""Values computed from the settings, used outside the config package."""

from copy import deepcopy
import hashlib
import json
import math

import numpy as np
from numpy.typing import NDArray

from .primitives import Settings

Vector3 = tuple[float, float, float]
# Rotors as (x, y, spin direction: 1 is ccw), positions (m), and unit axes.
RotorLayout = tuple[
    tuple[tuple[float, float, int], ...], tuple[Vector3, ...], tuple[Vector3, ...]
]

# Settings each calibration depends on (seeds excluded: turn-on biases change
# at every power-up anyway, which the startup gyro calibration handles).
FINGERPRINT_KEYS = {
    "imu": (
        "mount",
        "acceleration_mps2",
        "angular_rate_rad_s",
        "error_model",
        "imperfections",
        "temperature",
    ),
    "magnetometer": ("mount", "field_ut", "error_model"),
}

# Sensors whose samples Gazebo schedules on physics steps (the others are
# sampled by Python on odometry ticks).
GAZEBO_SCHEDULED_SENSORS = (
    "imu",
    "gps",
    "contacts",
    "baro",
    "magnetometer",
    "rangefinder",
    "camera",
    "lidar",
)


def sensor_fingerprint(sensors: Settings, kind: str) -> str:
    """Short hash of the sensor settings a calibration was made for."""
    section = sensors[kind]
    chosen = {}
    for key in FINGERPRINT_KEYS[kind]:
        value = deepcopy(section[key])
        if isinstance(value, dict):
            value.pop("seed", None)
        chosen[key] = value
    text = json.dumps(chosen, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def mount_pose(sensor: Settings) -> list[float]:
    """Return SDF x/y/z and fixed-axis roll/pitch/yaw in radians."""
    pose = sensor["mount"]
    return [*pose["position_m"], *map(math.radians, pose["rotation_deg"])]


def rotor_layout(vehicle: Settings) -> RotorLayout:
    """(rotors as (x, y, dir), positions, unit axes) for the vehicle section."""
    if not vehicle["rotors"]:
        arm, height = vehicle["arm_offset_m"], vehicle["rotor_height_m"]
        square = ((arm, arm, 1), (-arm, -arm, 1), (arm, -arm, -1), (-arm, arm, -1))
        return (
            square,
            tuple((x, y, height) for x, y, _ in square),
            ((0.0, 0.0, 1.0),) * 4,
        )
    rotors: list[tuple[float, float, int]] = []
    positions: list[Vector3] = []
    axes: list[Vector3] = []
    for rotor in vehicle["rotors"]:
        x, y, z = map(float, rotor["position_m"])
        axis = np.asarray(rotor["axis"], float)
        axis_x, axis_y, axis_z = (axis / np.linalg.norm(axis)).tolist()
        rotors.append((x, y, 1 if rotor["direction"] == "ccw" else -1))
        positions.append((x, y, z))
        axes.append((axis_x, axis_y, axis_z))
    return tuple(rotors), tuple(positions), tuple(axes)


def rotor_scale(motors: Settings, key: str, count: int) -> NDArray[np.float64]:
    """Per-rotor scale factors; an empty list means 1 for every rotor."""
    values = motors[key]
    return np.ones(count) if not values else np.asarray(values, float)


def wind_effects_enabled(wind: Settings) -> bool:
    """Whether generated worlds need Gazebo WindEffects (wind or still-air drag)."""
    return bool(wind["enabled"] or wind["still_air_drag"])


def sample_timing_warnings(data: Settings) -> list[str]:
    """Gazebo-scheduled streams whose period is not a whole number of
    physics steps.

    Gazebo publishes on the first step at or after each period, so such a
    stream alternates between the neighbouring whole-step intervals: a
    200 Hz IMU on 2 ms steps gives 4 and 6 ms (5 ms mean). Timestamps stay
    exact and the mean rate is kept, but per-sample intervals jitter (see
    docs/2_simulation.md#simulator-environment-audit). Returns one message
    per affected stream (odometry included); [] when all are aligned.
    """
    step_s = data["simulation"]["step_s"]
    streams = {"control.odometry_rate_hz": data["control"]["odometry_rate_hz"]}
    for name in GAZEBO_SCHEDULED_SENSORS:
        sensor = data["sensors"][name]
        if sensor.get("enabled", True):
            streams[f"sensors.{name}.rate_hz"] = sensor["rate_hz"]
    warnings = []
    for key, rate_hz in streams.items():
        steps = 1 / (rate_hz * step_s)
        if abs(steps - round(steps)) < 1e-6:
            continue
        low_ms, high_ms = (
            1e3 * step_s * n for n in (math.floor(steps), math.ceil(steps))
        )
        warnings.append(
            f"{key} = {rate_hz:g} Hz is not a multiple of the {1e3 * step_s:g} ms "
            f"physics step: sample intervals alternate between {low_ms:g} and "
            f"{high_ms:g} ms (mean rate kept)"
        )
    return warnings
