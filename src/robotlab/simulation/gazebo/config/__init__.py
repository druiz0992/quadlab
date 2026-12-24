"""Settings of drone and wheeled-robot runs, read from JSON files.

Start with ``load_drone_config`` in loader.py. It works in four steps:

1. layers.py reads the files and merges them over the defaults
   (defaults.py). A later file wins.
2. schema.py checks the type and sign of every setting. Lists such as
   rotors or zones have their own checks in entries.py.
3. sensor_checks.py, run_checks.py, and vehicle_checks.py check limits and
   settings that depend on each other. For example, the lowest range of a
   lidar must be below its highest range.
4. loader.py builds the vehicle properties and returns a ``DroneConfig``.

derived.py computes values from the settings for other packages. Every
problem in a file raises ValueError with the setting's name.

No simulator is needed to load settings.
"""

from .defaults import DEFAULTS, WORLD_ELEVATION_M, stream_timing
from .derived import (
    mount_pose,
    rotor_layout,
    rotor_scale,
    sample_timing_warnings,
    sensor_fingerprint,
    wind_effects_enabled,
)
from .layers import ConfigPaths, merge, read_layers, requested_robot_kind
from .loader import DroneConfig, load_drone_config
from .primitives import number
from .run_checks import MISSION_TYPES, RECORD_MODES

__all__ = [
    "ConfigPaths",
    "DEFAULTS",
    "DroneConfig",
    "MISSION_TYPES",
    "RECORD_MODES",
    "WORLD_ELEVATION_M",
    "load_drone_config",
    "merge",
    "mount_pose",
    "number",
    "read_layers",
    "requested_robot_kind",
    "rotor_layout",
    "rotor_scale",
    "sample_timing_warnings",
    "sensor_fingerprint",
    "stream_timing",
    "wind_effects_enabled",
]
