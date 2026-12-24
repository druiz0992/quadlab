"""Gazebo sensors on a vehicle body, for drones and wheeled robots.

``add_body_sensors`` is the entry point; each sensor has its own function.
To add a sensor, write an ``add_...`` function, call it there, and list its
name in ``MOUNTED_SENSORS`` if it has a configurable mount.
"""

import math
from typing import Any
import xml.etree.ElementTree as ET

from .config import mount_pose
from .sdf import element, fill, joined

# SDF sensors that take a configured body-relative mount pose.
MOUNTED_SENSORS = {
    "imu",
    "gps",
    "camera",
    "lidar",
    "baro",
    "rangefinder",
    "magnetometer",
}


def add_body_sensors(base: ET.Element, sensors: dict[str, Any]) -> None:
    """Attach the configured sensors to ``base`` (a vehicle body link).

    Contacts watch the link's collision named ``body``; every mounted sensor
    gets its configured pose, and disabled sensors are removed again. Topics
    are the shared ``/robotlab/<kind>`` names, so ingress is vehicle
    independent.
    """
    add_contact_sensor(base, sensors["contacts"])
    add_imu(base, sensors["imu"])
    add_gps(base, sensors["gps"])
    add_barometer(base, sensors["baro"])
    if sensors["camera"]["enabled"]:
        add_camera(base, sensors["camera"])
    if sensors["lidar"]["enabled"]:
        add_lidar(base, sensors["lidar"])
    if sensors["rangefinder"]["enabled"]:
        # One ray along the sensor's +x axis; the mount points it down.
        add_ray_sensor(
            base, "rangefinder", sensors["rangefinder"], horizontal=(1, 0, 0)
        )
    if sensors["magnetometer"]["enabled"]:
        add_magnetometer(base, sensors["magnetometer"])

    for sensor in list(base.findall("sensor")):
        name = sensor.get("name", "")
        if name in MOUNTED_SENSORS:
            element(sensor, "pose", joined(mount_pose(sensors[name])))
        if not sensors["contacts" if name == "contact" else name]["enabled"]:
            base.remove(sensor)


def add_contact_sensor(base: ET.Element, settings: dict[str, Any]) -> None:
    """Reports what the collision named ``body`` touches."""
    contact = element(base, "sensor", name="contact", type="contact")
    fill(contact, dict(always_on="true", update_rate=settings["rate_hz"]))
    fill(
        element(contact, "contact"), dict(collision="body", topic="/robotlab/contacts")
    )


def add_imu(base: ET.Element, settings: dict[str, Any]) -> None:
    """Accelerometer (m/s²) and gyro (rad/s) with noise per axis."""
    imu = element(base, "sensor", name="imu", type="imu")
    fill(
        imu,
        dict(always_on="true", update_rate=settings["rate_hz"], topic="/robotlab/imu"),
    )
    imu_settings = element(imu, "imu")
    for section, field in (
        ("linear_acceleration", "acceleration_mps2"),
        ("angular_velocity", "angular_rate_rad_s"),
    ):
        component = element(imu_settings, section)
        error = settings[field]
        for i, axis in enumerate("xyz"):
            add_noise(
                element(component, axis), error["bias"][i], error["noise_stddev"][i]
            )


def add_gps(base: ET.Element, settings: dict[str, Any]) -> None:
    """GPS position (noise in m) and velocity (noise in m/s).

    RTK replaces the position error, so Gazebo adds none then. Otherwise the
    receiver would report centimetres on fixes that are off by more.
    """
    rtk = settings["rtk"]["enabled"]
    gps = element(base, "sensor", name="gps", type="navsat")
    fill(gps, dict(always_on="true", update_rate=settings["rate_hz"]))
    gps_settings = element(gps, "navsat")
    for section, fields in (
        ("position_sensing", ("horizontal_position_m", "vertical_position_m")),
        ("velocity_sensing", ("horizontal_velocity_mps", "vertical_velocity_mps")),
    ):
        component = element(gps_settings, section)
        for axis, field in zip(("horizontal", "vertical"), fields):
            error = settings[field]
            if rtk and section == "position_sensing":
                error = dict(bias=0.0, noise_stddev=0.0)
            # gz-sensors8 applies horizontal position noise directly to degrees,
            # despite SDF documenting metres. Convert to angular units. A shared
            # lat/lon model makes longitude metre errors scale by cos(latitude).
            scale = (
                math.degrees(1 / 6378137.0) if field == "horizontal_position_m" else 1.0
            )
            add_noise(
                element(component, axis),
                error["bias"] * scale,
                error["noise_stddev"] * scale,
            )
    element(gps, "topic", "/robotlab/gps")


def add_barometer(base: ET.Element, settings: dict[str, Any]) -> None:
    """Gazebo air-pressure sensor; pressure in Pa from the standard atmosphere.

    Gazebo reports pressure for the sensor's world z treated as height above
    sea level. The installed gz-sensors 8 ignores <reference_altitude>, so it
    is omitted; the mission shifts pressure to the world elevation in Python
    (sensors/gazebo.py, baro_datum_message). Opening this SDF directly gives
    the sea-level datum.
    """
    baro = element(base, "sensor", name="baro", type="air_pressure")
    element(baro, "always_on", "true")
    element(baro, "update_rate", settings["rate_hz"])
    element(baro, "topic", "/robotlab/baro")
    air = element(baro, "air_pressure")
    error = settings["pressure_pa"]
    add_noise(element(air, "pressure"), error["bias"], error["noise_stddev"])


def add_magnetometer(base: ET.Element, settings: dict[str, Any]) -> None:
    """Gazebo magnetometer on /robotlab/magnetometer; native noise µT -> tesla.

    It reports the world <magnetic_field> rotated into the sensor axes.
    """
    sensor = element(base, "sensor", name="magnetometer", type="magnetometer")
    element(sensor, "always_on", "true")
    element(sensor, "update_rate", settings["rate_hz"])
    element(sensor, "topic", "/robotlab/magnetometer")
    magnetometer = element(sensor, "magnetometer")
    error = settings["field_ut"]
    for i, axis in enumerate("xyz"):
        add_noise(
            element(magnetometer, axis),
            error["bias"][i] * 1e-6,
            error["noise_stddev"][i] * 1e-6,
        )


def add_camera(base: ET.Element, settings: dict[str, Any]) -> None:
    """Colour camera on /robotlab/camera, pinhole or fisheye."""
    lens = settings["lens"]["type"]
    kind = "camera" if lens == "pinhole" else "wideanglecamera"
    sensor = element(base, "sensor", name="camera", type=kind)
    fill(
        sensor,
        dict(
            topic="/robotlab/camera", update_rate=settings["rate_hz"], always_on="true"
        ),
    )
    camera = element(sensor, "camera")
    element(camera, "horizontal_fov", settings["horizontal_fov_rad"])
    fill(
        element(camera, "image"),
        dict(width=settings["width"], height=settings["height"], format="R8G8B8"),
    )
    fill(element(camera, "clip"), dict(near=settings["near_m"], far=settings["far_m"]))
    error = settings["intensity"]
    add_noise(camera, error["bias"], error["noise_stddev"])
    if lens != "pinhole":
        # Native Gazebo fisheye; verified to render headless with ogre2.
        fill(
            element(camera, "lens"),
            dict(
                type=lens,
                scale_to_hfov="true",
                cutoff_angle=settings["horizontal_fov_rad"] / 2,
                env_texture_size=512,
            ),
        )


def add_lidar(base: ET.Element, settings: dict[str, Any]) -> None:
    """Lidar turning a full circle, with one or several rows of beams."""
    vertical = None
    if settings["vertical_samples"] > 1:
        vertical = (
            settings["vertical_samples"],
            math.radians(settings["vertical_min_angle_deg"]),
            math.radians(settings["vertical_max_angle_deg"]),
        )
    add_ray_sensor(
        base,
        "lidar",
        settings,
        horizontal=(settings["samples"], -3.14159265, 3.14159265),
        vertical=vertical,
    )


def add_ray_sensor(
    base: ET.Element,
    name: str,
    settings: dict[str, Any],
    *,
    horizontal: tuple[int, float, float],
    vertical: tuple[int, float, float] | None = None,
) -> None:
    """Gazebo gpu_lidar publishing LaserScan on /robotlab/<name>.

    horizontal and vertical are (samples, min_angle_rad, max_angle_rad);
    vertical None gives a single scan plane. Requires the rendering system.
    """
    sensor = element(base, "sensor", name=name, type="gpu_lidar")
    element(sensor, "topic", f"/robotlab/{name}")
    element(sensor, "always_on", "true")
    element(sensor, "update_rate", settings["rate_hz"])
    lidar = element(sensor, "lidar")
    scan = element(lidar, "scan")
    for axis, values in (("horizontal", horizontal), ("vertical", vertical)):
        if values is None:
            continue
        samples, low, high = values
        fill(
            element(scan, axis),
            dict(samples=samples, resolution=1, min_angle=low, max_angle=high),
        )
    fill(
        element(lidar, "range"),
        dict(min=settings["min_range_m"], max=settings["max_range_m"], resolution=0.01),
    )
    error = settings["range_m"]
    add_noise(lidar, error["bias"], error["noise_stddev"])


def add_noise(parent: ET.Element, bias: float, stddev: float) -> None:
    """SDF Gaussian mean implements a signed deterministic bias."""
    if bias == 0 and stddev == 0:
        return
    if parent.tag in {"camera", "lidar"}:
        model = element(parent, "noise")
        element(model, "type", "gaussian")
    else:
        model = element(parent, "noise", type="gaussian")
    element(model, "mean", bias)
    element(model, "stddev", stddev)
