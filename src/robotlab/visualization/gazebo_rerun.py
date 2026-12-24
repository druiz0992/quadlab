"""Rerun recording of a Gazebo mission (``flight.rrd`` and the live window).

``GazeboRerunRecorder`` is what the mission talks to. It passes the work on:

| File | Shows |
| --- | --- |
| ``rerun_stream.py`` | nothing itself: file, viewer, time, and graph samples |
| ``rerun_layout.py`` | arrangement of the window |
| ``scene_view.py`` | vehicle, sensor mounts, obstacles |
| ``message_view.py`` | Gazebo messages: motion and sensors |
| ``estimate_view.py`` | estimator output next to the truth |
| ``path_view.py`` | the line a vehicle leaves behind |

This file adds the vehicle's status: motors, battery, failsafe, keyboard
effects, and plug-in debug values. Nothing here influences the flight.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .estimate_view import EstimateView
from .message_view import MessageView
from .rerun_layout import DRONE_TABS, mission_layout
from .rerun_stream import RerunStream, open_stream
from .scene_view import SceneView

FAILSAFE_LEVELS = {"normal": 0, "warned": 1, "returning": 2, "landing": 3, "landed": 4}


class GazeboRerunRecorder:
    """Records one mission (see module docs). Times are simulation seconds."""

    def __init__(
        self,
        world: Path,
        output: Path,
        target: ArrayLike | None,
        headless: bool,
        *,
        body_size: ArrayLike = (0.48, 0.48, 0.12),
        optical_flow_mount: Mapping[str, Any] | None = None,
        vehicle_model: str = "drone",
        body_color: Sequence[int] = (40, 100, 220),
        time_series_tabs: Iterable[tuple[str, str]] = DRONE_TABS,
        title: str = "World and drone",
    ) -> None:
        """``target`` is the waypoint of velocity mode (m) or None;
        ``headless`` records without opening the viewer. ``vehicle_model`` is
        the vehicle's name in Gazebo; Rerun draws it at ``world/<name>``."""
        self.vehicle = vehicle_model
        color = list(body_color)
        self.stream: RerunStream = open_stream(
            output,
            lambda blueprint: mission_layout(blueprint, title, time_series_tabs),
            live=not headless,
        )
        self.scene = SceneView(self.stream, world, vehicle_model)
        self.scene.draw(
            body_size_m=body_size,
            body_color=color,
            target_m=target,
            optical_flow_mount=optical_flow_mount,
        )
        self.estimates = EstimateView(self.stream)
        self.messages = MessageView(
            self.stream,
            self.scene,
            self.estimates,
            vehicle=vehicle_model,
            body_color=color,
            target_m=target,
            output=output,
        )

    def close(self) -> None:
        """Draw the paths to their ends and finish the file."""
        self.messages.finish()
        self.estimates.finish()
        self.stream.close()

    # Passed on to the views -------------------------------------------------

    @property
    def counts(self) -> Counter:
        """Number of recorded messages per kind."""
        return self.messages.counts

    def log(self, kind: str, message: Any, t: float) -> None:
        """Show a Gazebo message (message_view.py)."""
        self.messages.log(kind, message, t)

    def log_camera_image(self, image: NDArray[np.uint8], t: float) -> None:
        """Show a processed camera frame (message_view.py)."""
        self.messages.log_camera_image(image, t)

    def log_lidar_points(
        self,
        points_body: NDArray[np.float64],
        t: float,
        reflectivity: ArrayLike | None = None,
    ) -> None:
        """Show processed lidar points in body axes (message_view.py)."""
        self.messages.log_lidar_points(points_body, t, reflectivity)

    def log_estimate(self, sample: Any) -> None:
        """Show an estimate next to the truth (estimate_view.py)."""
        self.estimates.log(sample)

    def add_obstacle(self, name: str, size: ArrayLike) -> None:
        """Show an obstacle spawned at run time (scene_view.py)."""
        self.scene.add_obstacle(name, size)

    def remove_obstacle(self, name: str) -> None:
        """Hide a removed obstacle (scene_view.py)."""
        self.scene.remove_obstacle(name)

    def log_opponent(self, state: Any) -> None:
        """Move a race opponent (scene_view.py)."""
        self.stream.set_time(state.sim_time_ns * 1e-9)
        self.scene.move_opponent(state.name, state.position_m, state.quaternion_xyzw)

    def log_vector(
        self,
        path: str,
        values: Iterable[float],
        labels: Iterable[str] = ("x", "y", "z"),
    ) -> None:
        """Log each component of a vector as its own time series."""
        self.stream.vector(path, values, labels)

    # Status -----------------------------------------------------------------

    def log_effect(self, event: Mapping[str, Any]) -> None:
        """Effect switch from keyboard flight: status series plus an event line."""
        self.stream.set_time(event["sim_time_ns"] * 1e-9)
        self.stream.scalar(f"status/effect_{event['effect']}", float(event["on"]))
        if "soc" in event:  # one-shot battery action
            text = f"{event['effect']}: charge {event['soc']:.0%}"
        else:
            text = f"{event['effect']} {'ON' if event['on'] else 'off'}"
        self.stream.log("events/effects", self.stream.rr.TextLog(text))

    def log_failsafe(self, event: Mapping[str, Any]) -> None:
        """Failsafe state change: status level plus an event line."""
        self.stream.scalar("status/failsafe_state", FAILSAFE_LEVELS[event["state"]])
        text = (
            f"{event['state']} at {event['remaining_pct']:.0f}% / "
            f"{event['voltage_v']:.2f} V"
        )
        self.stream.log("events/failsafe", self.stream.rr.TextLog(text))

    def log_status(self, name: str, t: float, value: float) -> None:
        """Sensor health indicator time series (see experiments/common/sensor_pipeline.py)."""
        self.stream.set_time(t)
        self.stream.scalar(f"status/{name}", float(value))

    def log_battery_monitor(self, reading: Any) -> None:
        """Measured battery values from the power-module model."""
        self.stream.set_time(reading.sim_time_ns * 1e-9)
        for name in ("voltage_v", "current_a", "remaining_pct"):
            self.stream.scalar(f"battery/measured/{name}", getattr(reading, name))

    def log_optical_flow(self, reading: Any) -> None:
        """Optical-flow rates and distance; invalid samples log validity only."""
        stream = self.stream
        stream.set_time(reading.sim_time_ns * 1e-9)
        stream.scalar("downward/flow_valid", float(reading.valid))
        stream.scalar("status/optical_flow_valid", float(reading.valid))
        if reading.valid:
            stream.vector("downward/flow_rad_s", reading.flow_rad_s, ("y", "z"))
            stream.scalar("downward/flow_distance_m", reading.distance_m)

    def log_powertrain(
        self,
        battery: Any | None,
        ground_effect_factors: Iterable[float],
        thrust_available: Iterable[float] = (),
    ) -> None:
        """Battery voltage/SoC/current and per-rotor ground-effect factors.

        Logged at the current simulation time (set by the latest odometry).
        """
        if battery is not None:
            for name in ("terminal_v", "soc", "current_a", "temperature_c"):
                self.stream.scalar(f"battery/{name}", getattr(battery, name))
        for index, factor in enumerate(ground_effect_factors):
            self.stream.scalar(f"battery/ground_effect/rotor_{index}", factor)
        # Motor health: maximum thrust available vs healthy (1 = healthy).
        for index, fraction in enumerate(thrust_available):
            self.stream.scalar(f"status/motor_{index}_thrust_available", fraction)

    def log_actuator_event(self, event: Mapping[str, Any]) -> None:
        """Show published motor thrust targets (N), never inferred applied forces."""
        if event["status"] not in {"published", "expired", "stopped"}:
            return
        if event["sim_time_ns"] is None or event.get("thrust_n") is None:
            return
        self.stream.set_time(event["sim_time_ns"] * 1e-9)
        for index, thrust_n in enumerate(event["thrust_n"]):
            self.stream.scalar(f"actuators/thrust_target_n/rotor_{index}", thrust_n)

    def log_algorithm_debug(
        self,
        name: str,
        sim_time_ns: int,
        values: Iterable[float],
        labels: Iterable[str],
    ) -> None:
        """A plug-in's debug series under ``algorithms/<name>`` at its own time."""
        self.stream.set_time(sim_time_ns * 1e-9)
        self.stream.vector(f"algorithms/{name}", values, labels)
