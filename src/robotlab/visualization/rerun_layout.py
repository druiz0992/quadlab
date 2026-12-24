"""Arrangement of the Rerun window: 3D view, camera, and graph tabs."""

from collections.abc import Iterable
from typing import Any

# Graph tabs of the multirotor layout: (entity origin, tab name).
DRONE_TABS = (
    ("estimation", "EKF vs truth"),
    ("actuators/thrust_target_n", "Rotor thrust targets (N)"),
    ("imu", "IMU"),
    ("gps", "GPS"),
    ("baro", "Barometer"),
    ("magnetometer", "Magnetometer"),
    ("downward", "Rangefinder and flow"),
    ("battery", "Battery"),
    ("status", "Sensor status"),
    ("aero", "Aerodynamics"),
    ("tracking", "Waypoint error"),
)


def mission_layout(blueprint: Any, title: str, tabs: Iterable[tuple[str, str]]) -> Any:
    """3D view named ``title`` on the left, camera and ``tabs`` on the right.

    ``blueprint`` is the ``rerun.blueprint`` module.
    """
    # The ground is the view's line grid, not logged geometry: Rerun frames
    # the initial camera on the scene's bounds, and a 100 m ground box made it
    # start zoomed far out.
    world = blueprint.Spatial3DView(
        origin="world",
        name=title,
        line_grid=blueprint.LineGrid3D(
            visible=True, spacing=1.0, color=[100, 120, 100, 160]
        ),
    )
    graphs = [
        blueprint.TimeSeriesView(origin=origin, name=name) for origin, name in tabs
    ]
    return blueprint.Blueprint(
        blueprint.Horizontal(
            world,
            blueprint.Vertical(
                blueprint.Spatial2DView(origin="camera", name="Vehicle camera"),
                blueprint.Tabs(
                    *graphs, blueprint.TextLogView(origin="events", name="Contacts")
                ),
            ),
        )
    )
