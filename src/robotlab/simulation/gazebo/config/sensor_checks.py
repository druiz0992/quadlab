"""Limits of the sensor settings, and settings that depend on each other.

Each function receives all the settings and raises ValueError at the first
problem. ``check_settings`` in run_checks.py calls them.
"""

import math

from ....sensors.imaging.lidar_returns import RETURN_MODES
from .primitives import Settings

# Gazebo projections: pinhole uses the camera sensor; others the wideanglecamera.
LENS_TYPES = (
    "pinhole",
    "equidistant",
    "stereographic",
    "equisolid_angle",
    "orthographic",
)


def check_gps_dropout(data: Settings) -> None:
    """The chance of losing a fix is at most 1."""
    if data["sensors"]["gps"]["dropout"]["probability"] > 1:
        raise ValueError("GPS dropout probability must be in [0, 1]")


def check_gps_receiver(data: Settings) -> None:
    """Only one error model, and enough satellites for a fix."""
    gps = data["sensors"]["gps"]
    if gps["rtk"]["enabled"] and gps["error_model"]["enabled"]:
        raise ValueError("Choose sensors.gps.rtk or sensors.gps.error_model, not both")
    if gps["receiver"]["satellites"] < 4 + gps["receiver"]["satellite_variation"]:
        raise ValueError("gps receiver satellites must leave at least 4 in view")


def check_imu(data: Settings) -> None:
    """Startup calibration needs a still vehicle; imperfection limits."""
    imu = data["sensors"]["imu"]
    if (
        imu["calibration"]["startup_gyro_calibration_s"] > 0
        and not data["simulation"]["start_on_ground"]
    ):
        raise ValueError(
            "imu startup_gyro_calibration_s needs simulation.start_on_ground "
            "(the vehicle must be still)"
        )
    imperfections = imu["imperfections"]
    if imperfections["sample_drop_probability"] > 1:
        raise ValueError("imu imperfections sample_drop_probability must be <= 1")
    for key in ("accel_cross_coupling", "gyro_cross_coupling"):
        if any(imperfections[key][i][i] for i in range(3)):
            raise ValueError(f"imu imperfections {key} diagonal must be zero")


def check_lidar_channels(data: Settings) -> None:
    """Vertical angles of the lidar channels, and the limits of its effects."""
    lidar = data["sensors"]["lidar"]
    low, high = lidar["vertical_min_angle_deg"], lidar["vertical_max_angle_deg"]
    if not -90 <= low <= high <= 90:
        raise ValueError("Lidar vertical angles must satisfy -90 <= min <= max <= 90")
    if lidar["effects"]["dropout_probability"] > 1:
        raise ValueError("lidar effects dropout_probability must be in [0, 1]")
    if lidar["effects"]["scan_time_s"] > 1:
        raise ValueError("lidar effects scan_time_s must be at most 1 s")
    if lidar["vertical_samples"] > 1 and low == high:
        raise ValueError("Multi-channel lidar requires vertical_min < vertical_max")


def check_lidar_returns(data: Settings) -> None:
    """Return mode; fog only affects the lidar through its detection effect."""
    lidar = data["sensors"]["lidar"]
    if lidar["effects"]["return_mode"] not in RETURN_MODES:
        raise ValueError(
            f"sensors.lidar.effects.return_mode must be one of {RETURN_MODES}"
        )
    if (
        lidar["enabled"]
        and data["environment"]["weather"]["visibility_m"] is not None
        and not lidar["effects"]["detection"]["enabled"]
    ):
        raise ValueError(
            "environment.weather.visibility_m attenuates lidar returns only "
            "through sensors.lidar.effects.detection; enable it"
        )


def check_rangefinder(data: Settings) -> None:
    """The lowest range is below the highest range."""
    rangefinder = data["sensors"]["rangefinder"]
    if rangefinder["min_range_m"] >= rangefinder["max_range_m"]:
        raise ValueError("rangefinder: minimum range must be less than maximum")


def check_optical_flow(data: Settings) -> None:
    """Distance range; it is sampled from odometry, so it cannot be faster."""
    flow = data["sensors"]["optical_flow"]
    if flow["min_distance_m"] >= flow["max_distance_m"]:
        raise ValueError("optical_flow: minimum distance must be less than maximum")
    if flow["rate_hz"] > data["control"]["odometry_rate_hz"]:
        raise ValueError("optical_flow rate_hz cannot exceed odometry_rate_hz")


def check_battery_monitor(data: Settings) -> None:
    """Needs a battery; it is sampled with odometry, so it cannot be faster."""
    monitor = data["sensors"]["battery_monitor"]
    if monitor["enabled"] and not data["battery"]["enabled"]:
        raise ValueError("sensors.battery_monitor requires battery.enabled")
    if monitor["rate_hz"] > data["control"]["odometry_rate_hz"]:
        raise ValueError("battery_monitor rate_hz cannot exceed odometry_rate_hz")


def check_view_ranges(data: Settings) -> None:
    """Nearest and farthest distance the camera and lidar can see."""
    for name, low, high in (
        ("camera", "near_m", "far_m"),
        ("lidar", "min_range_m", "max_range_m"),
    ):
        sensor = data["sensors"][name]
        if sensor[low] >= sensor[high]:
            raise ValueError(f"{name}: minimum range must be less than maximum")


def check_camera_lens(data: Settings) -> None:
    """Lens type, and a field of view that this lens can have."""
    camera = data["sensors"]["camera"]
    lens = camera["lens"]["type"]
    if lens not in LENS_TYPES:
        raise ValueError(f"camera lens type must be one of {', '.join(LENS_TYPES)}")
    # The small margin accepts a full circle written with rounded digits.
    fov_limit = math.pi if lens == "pinhole" else 2 * math.pi + 1e-4
    if not 0 < camera["horizontal_fov_rad"] < fov_limit:
        raise ValueError(
            "Camera horizontal FOV must be in (0, pi) for pinhole, (0, 2*pi] for wide-angle"
        )


def check_lidar_samples(data: Settings) -> None:
    """A scan needs a first and a last beam."""
    if data["sensors"]["lidar"]["samples"] < 2:
        raise ValueError("Lidar requires at least two samples")


def check_sensor_rates(data: Settings) -> None:
    """No sensor is faster than the physics."""
    for sensor in data["sensors"].values():
        if sensor["rate_hz"] > 1 / data["simulation"]["step_s"]:
            raise ValueError("Sensor rate exceeds physics rate")
