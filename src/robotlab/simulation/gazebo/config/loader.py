"""Load the settings of a drone or wheeled-robot run."""

from dataclasses import dataclass, field
import hashlib
import json

from ....core.vehicle import DroneProperties
from ....core.wheeled_vehicle import WheeledProperties
from ...aerodynamics import site_air_density_kg_m3
from ...wheeled.config import (
    MUJOCO_KINDS,
    ROBOT_KINDS,
    WHEELED_KINDS,
    preset_layer,
    validate_ground_vehicle,
)
from .defaults import DEFAULTS, WORLD_ELEVATION_M
from .layers import ConfigPaths, Layer, merge_layers, read_layers, robot_kind
from .primitives import Settings
from .run_checks import check_settings
from .schema import validate_tree
from .vehicle_checks import check_hover_thrust, check_payload, drone_properties


@dataclass(frozen=True)
class DroneConfig:
    """Checked settings, and the vehicle they describe.

    ``data`` has the same structure as ``DEFAULTS``. ``sources`` lists the
    files in the order they were applied. ``provenance`` tells which file
    set each setting, for example ``{"wind.enabled": "windy.json"}``.
    ``wheeled`` is only set for a rover, car, or tractor.
    """

    data: Settings
    properties: DroneProperties
    sources: tuple[str, ...] = ()
    provenance: dict[str, str] = field(default_factory=dict)
    wheeled: WheeledProperties | None = None

    @property
    def kind(self) -> str:
        """Robot family: ``multirotor``, ``rover``, ``car``, or ``tractor``."""
        return str(self.data["robot"]["kind"])

    @property
    def render_sensors(self) -> bool:
        """Whether a sensor is on that Gazebo must render on the GPU."""
        return any(
            self.data["sensors"][name]["enabled"]
            for name in ("camera", "lidar", "rangefinder")
        )

    @property
    def content_hash(self) -> str:
        """SHA-256 of the settings; equal settings give the same hash."""
        return hashlib.sha256(
            json.dumps(self.data, sort_keys=True).encode()
        ).hexdigest()


def load_drone_config(
    paths: ConfigPaths = None,
    *,
    render_sensors: bool = False,
    site_elevation_m: float = WORLD_ELEVATION_M,
    robot: str | None = None,
) -> DroneConfig:
    """Load the default settings, changed by zero or more JSON files.

    Later files win over earlier ones (layers.py explains merging). Only the
    merged result is checked, so one file alone may be incomplete.

    - ``render_sensors`` turns the camera and lidar on.
    - ``site_elevation_m`` is the height of the world above sea level (m).
      It gives the air density when ``aerodynamics.air_density_kg_m3`` is
      ``"site"``, so the returned settings always hold a number.
    - ``robot`` is the ``--robot`` option. For a rover, car, or tractor, the
      built-in settings of that robot are applied before the files.

    Raises ValueError if a file cannot be read or a setting is not valid.
    """
    layers, kind = _robot_layers(paths, robot)
    data, provenance = merge_layers(layers)
    validate_tree(data, DEFAULTS)
    check_settings(data)
    _resolve_air_density(data, site_elevation_m)
    properties = drone_properties(data)
    check_payload(data)
    check_hover_thrust(data, properties)
    if render_sensors:
        for name in ("camera", "lidar"):
            data["sensors"][name]["enabled"] = True
    return DroneConfig(
        data,
        properties,
        tuple(source for source, _ in layers),
        provenance,
        _wheeled_properties(data, kind),
    )


def _robot_layers(paths: ConfigPaths, robot: str | None) -> tuple[list[Layer], str]:
    """The layers to merge, starting with the robot's preset, and its kind."""
    layers = read_layers(paths)
    if robot is not None and robot not in ROBOT_KINDS + MUJOCO_KINDS:
        raise ValueError(f"--robot must be one of {', '.join(ROBOT_KINDS)}")
    kind = robot_kind(robot, layers)
    if kind != "multirotor":
        layers.insert(0, (f"robot preset {kind}", preset_layer(kind)))
    return layers, kind


def _resolve_air_density(data: Settings, site_elevation_m: float) -> None:
    """Replace the word ``"site"`` with the air density there (kg/m³)."""
    aero = data["aerodynamics"]
    if aero["air_density_kg_m3"] == "site":
        aero["air_density_kg_m3"] = site_air_density_kg_m3(
            site_elevation_m, data["environment"]["ambient_temperature_c"]
        )


def _wheeled_properties(data: Settings, kind: str) -> WheeledProperties | None:
    """Check and build the wheeled vehicle; None for a multirotor."""
    if kind not in WHEELED_KINDS:
        return None
    validate_ground_vehicle(data)
    return WheeledProperties.from_settings(
        kind, data["ground_vehicle"], data["aerodynamics"]["air_density_kg_m3"]
    )
