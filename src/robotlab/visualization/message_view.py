"""Gazebo messages in Rerun: one small method per kind of message.

To show a new kind of message, write a method and add it to ``_handlers``.
Kinds without a method are ignored.
"""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..sensors.barometer import pressure_to_altitude
from ..sensors.gazebo import lidar_points, rangefinder_distance, rgb_image
from ..simulation.gazebo.messages import vector
from .estimate_view import EstimateView
from .path_view import PathView
from .rerun_stream import RerunStream
from .scene_view import SceneView


class MessageView:
    """Shows the vehicle's motion and its sensors.

    ``counts`` holds the number of messages per kind. ``target_m`` is the
    waypoint of velocity mode, or None.
    """

    def __init__(
        self,
        stream: RerunStream,
        scene: SceneView,
        estimates: EstimateView,
        *,
        vehicle: str,
        body_color: list[int],
        target_m: ArrayLike | None,
        output: Path,
    ) -> None:
        self.counts: Counter = Counter()
        self._stream, self._scene, self._estimates = stream, scene, estimates
        self._vehicle, self._output = vehicle, output
        self._target_m = None if target_m is None else np.asarray(target_m, float)
        self._path = PathView(stream, "world/path", body_color)
        self._handlers: dict[str, Callable[[Any], None]] = {
            "odometry": self._odometry,
            "poses": self._poses,
            "imu": self._imu,
            "gps": self._gps,
            "magnetometer": self._magnetometer,
            "rangefinder": self._rangefinder,
            "baro": self._baro,
            "contacts": self._contacts,
            "camera": self._camera,
            "lidar": self._lidar,
        }

    def log(self, kind: str, message: Any, t: float) -> None:
        """Show a Gazebo message of ``kind`` at simulation time ``t`` (s)."""
        self.counts[kind] += 1
        self._stream.set_time(t)
        handler = self._handlers.get(kind)
        if handler is not None:
            handler(message)

    def finish(self) -> None:
        """Draw the vehicle's path up to its last position."""
        self._path.draw()

    # Motion -----------------------------------------------------------------

    def _odometry(self, message: Any) -> None:
        stream = self._stream
        position, q = vector(message.pose.position), message.pose.orientation
        pose = stream.rr.Transform3D(
            translation=position, quaternion=[q.x, q.y, q.z, q.w]
        )
        stream.log(f"world/{self._vehicle}", pose)
        self._estimates.add_truth(round(stream.time_s * 1e9), position)
        self._path.add(position)
        if self._target_m is not None:
            error = float(np.linalg.norm(position - self._target_m))
            stream.scalar("tracking/error_m", error)

    def _poses(self, message: Any) -> None:
        for pose in message.pose:
            if pose.name == "hook" and self._scene.tether_anchor is not None:
                self._tether(self._scene.tether_anchor, vector(pose.position))
            if pose.name in self._scene.obstacle_names:
                self._scene.move_obstacle(pose)

    def _tether(self, anchor_m: list[float], hook_m: NDArray[np.float64]) -> None:
        """Cable and hook. Gazebo gives link poses relative to the drone, so
        they are drawn in its frame."""
        rr, path = self._stream.rr, f"world/{self._vehicle}"
        cable = rr.LineStrips3D(
            [[anchor_m, hook_m.tolist()]], colors=[60, 60, 60], radii=0.006
        )
        self._stream.log(f"{path}/tether", cable)
        hook = rr.Points3D([hook_m], radii=0.03, colors=[90, 90, 90])
        self._stream.log(f"{path}/hook", hook)

    def _contacts(self, message: Any) -> None:
        for contact in message.contact:
            text = f"{contact.collision1.name} touches {contact.collision2.name}"
            self._stream.log("events/contact", self._stream.rr.TextLog(text))

    # Sensors shown as graphs ------------------------------------------------

    def _imu(self, message: Any) -> None:
        self._stream.vector("imu/accel", vector(message.linear_acceleration))
        self._stream.vector("imu/gyro", vector(message.angular_velocity))

    def _gps(self, message: Any) -> None:
        for label in ("latitude_deg", "longitude_deg", "altitude"):
            self._stream.scalar(f"gps/{label}", getattr(message, label))

    def _magnetometer(self, message: Any) -> None:
        field_ut = vector(message.field_tesla) * 1e6
        self._stream.vector("magnetometer/field_ut", field_ut)
        # Compass yaw (ENU, from east) assuming a level sensor and
        # ignoring declination: m_x = B_n sin(yaw), m_y = B_n cos(yaw).
        yaw = np.degrees(np.arctan2(field_ut[0], field_ut[1]))
        self._stream.scalar("magnetometer/level_yaw_deg", yaw)

    def _baro(self, message: Any) -> None:
        self._stream.scalar("baro/pressure_pa", message.pressure)
        # Pressure altitude above sea level, comparable with GPS altitude.
        altitude = pressure_to_altitude(message.pressure)
        self._stream.scalar("baro/altitude_m", altitude)

    def _rangefinder(self, message: Any) -> None:
        """Distance, and the ray from the sensor to the point it hit."""
        rr = self._stream.rr
        distance = rangefinder_distance(message)
        path = f"world/{self._vehicle}/sensors/rangefinder/ray"
        if not np.isfinite(distance):
            self._stream.log(path, rr.Clear(recursive=False))
            return
        self._stream.scalar("downward/range_m", distance)
        ray = rr.LineStrips3D([[[0, 0, 0], [distance, 0, 0]]], colors=[0, 220, 120])
        self._stream.log(path, ray)

    # Camera and lidar -------------------------------------------------------

    def _camera(self, message: Any) -> None:
        self._show_image(rgb_image(message))

    def log_camera_image(self, image: NDArray[np.uint8], t: float) -> None:
        """Log a processed camera frame at its delivery time (see camera_effects)."""
        self.counts["camera"] += 1
        self._stream.set_time(t)
        self._show_image(image)

    def _show_image(self, image: NDArray[np.uint8]) -> None:
        """Show a frame; the first one is also saved as ``camera-first.png``."""
        self._stream.log("camera/rgb", self._stream.rr.Image(image))
        if self.counts["camera"] == 1:
            from PIL import Image as PillowImage

            PillowImage.fromarray(image).save(self._output / "camera-first.png")

    def _lidar(self, message: Any) -> None:
        pose = self._scene.lidar_pose
        points = lidar_points(message, position_m=pose[:3], rotation_rad=pose[3:])
        self._show_points(points, None)

    def log_lidar_points(
        self,
        points_body: NDArray[np.float64],
        t: float,
        reflectivity: ArrayLike | None = None,
    ) -> None:
        """Log processed lidar points (body axes) under the moving drone.

        With ``reflectivity`` the points are coloured dark (weak) to bright
        (strong, 1 = white Lambertian at no loss), like intensity views of
        real lidar drivers.
        """
        self.counts["lidar"] += 1
        self._stream.set_time(t)
        colors = None
        if reflectivity is not None:
            strength = np.asarray(reflectivity, float)
            if len(strength) == len(points_body):
                level = np.clip(strength, 0.0, 1.0)[:, None]
                colors = (40 + level * np.array([215, 175, 15])).astype(np.uint8)
        self._show_points(points_body, colors)

    def _show_points(
        self, points_body: NDArray[np.float64], colors: NDArray[np.uint8] | None
    ) -> None:
        points = self._stream.rr.Points3D(points_body, radii=0.025, colors=colors)
        self._stream.log(f"world/{self._vehicle}/lidar", points)
