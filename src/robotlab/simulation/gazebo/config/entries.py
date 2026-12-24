"""Checks for settings that are lists, such as rotors, zones, and faults.

Each function receives the list and its full setting name, used in error
messages, and raises ValueError at the first problem. schema.py picks the
function from the setting's key.
"""

import math
import re
from typing import Any

from ....sensors.bus import STREAMS
from ....sensors.imu.faults import EVENT_TYPES as IMU_EVENT_TYPES, INSTRUMENTS
from ...motor_faults import EVENT_TYPES as MOTOR_EVENT_TYPES
from .primitives import Settings, number, vector3

ROTOR_KEYS = {"position_m", "direction", "axis"}
RACE_OPPONENT_KEYS = {
    "name",
    "speed_mps",
    "corner_accel_mps2",
    "lateral_offset_m",
    "color",
}
OBSERVER_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")


def validate_length_schedule(events: Any, name: str) -> None:
    """Winch targets: strictly increasing times, positive lengths."""
    if not isinstance(events, list):
        raise ValueError(f"{name} must be a list")
    previous = -1.0
    for event in events:
        if not isinstance(event, dict) or set(event) != {"time_s", "length_m"}:
            raise ValueError(f"{name} entries require time_s and length_m")
        number(event["time_s"], name, nonnegative=True)
        number(event["length_m"], name, positive=True)
        if event["time_s"] <= previous:
            raise ValueError(f"{name} times must strictly increase")
        previous = event["time_s"]


def validate_wind_schedule(events: Any, name: str) -> None:
    """Wind changes: strictly increasing times, each with a wind velocity."""
    if not isinstance(events, list):
        raise ValueError(f"{name} must be a list of wind events")
    previous = -1.0
    for event in events:
        if not isinstance(event, dict) or set(event) != {"time_s", "velocity_enu_mps"}:
            raise ValueError(f"{name} events require time_s and velocity_enu_mps")
        number(event["time_s"], name, nonnegative=True)
        if event["time_s"] <= previous:
            raise ValueError(f"{name} times must strictly increase")
        previous = event["time_s"]
        vector3(event["velocity_enu_mps"], f"{name}.velocity_enu_mps")


def validate_outages(intervals: Any, name: str) -> None:
    """Times without data: a list of [start, end] in seconds, start < end."""
    if not isinstance(intervals, list):
        raise ValueError(f"{name} must be a list of [start, end] intervals")
    for interval in intervals:
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError(f"{name} requires [start, end] intervals")
        for endpoint in interval:
            number(endpoint, name, nonnegative=True)
        if interval[0] >= interval[1]:
            raise ValueError(f"{name} requires start < end")


def validate_rotor_scales(scales: Any, name: str) -> None:
    """One positive factor per rotor (the count is checked with the layout)."""
    if not isinstance(scales, list):
        raise ValueError(f"{name} must be a list (one value per rotor)")
    for scale in scales:
        number(scale, name, positive=True)


def validate_matrix3(matrix: Any, name: str) -> None:
    """A 3×3 matrix of finite numbers, given as three rows."""
    if not isinstance(matrix, list) or len(matrix) != 3:
        raise ValueError(f"{name} must be a 3x3 matrix (three rows)")
    for row in matrix:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"{name} must be a 3x3 matrix (three rows)")
        for value in row:
            number(value, name)


def validate_points(points: Any, name: str) -> None:
    """A list of finite [x, y, z] points (may be empty)."""
    if not isinstance(points, list):
        raise ValueError(f"{name} must be a list of [x, y, z] points")
    for point in points:
        if not isinstance(point, list) or len(point) != 3:
            raise ValueError(f"{name} entries must be [x, y, z]")
        for value in point:
            number(value, name)


def validate_rotors(rotors: Any, name: str) -> None:
    """General rotor layout entries (see the vehicle section defaults)."""
    if not isinstance(rotors, list):
        raise ValueError(f"{name} must be a list of rotors")
    for rotor in rotors:
        if not isinstance(rotor, dict) or set(rotor) != ROTOR_KEYS:
            raise ValueError(f"{name} entries need exactly {sorted(ROTOR_KEYS)}")
        if rotor["direction"] not in ("ccw", "cw"):
            raise ValueError(f"{name} direction must be ccw or cw")
        validate_points([rotor["position_m"], rotor["axis"]], name)
        if not 0.99 < math.hypot(*rotor["axis"]) < 1.01:
            raise ValueError(f"{name} axis must be a unit vector")


def validate_dipoles(dipoles: Any, name: str) -> None:
    """A list of {position_m: [x, y, z], moment_am2: [mx, my, mz]}."""
    if not isinstance(dipoles, list):
        raise ValueError(f"{name} must be a list of dipoles")
    for dipole in dipoles:
        if not isinstance(dipole, dict) or set(dipole) != {"position_m", "moment_am2"}:
            raise ValueError(f"{name} entries need exactly position_m and moment_am2")
        validate_points([dipole["position_m"], dipole["moment_am2"]], name)


def validate_observers(observers: Any, name: str) -> None:
    """``algorithms.observers``: objects with a unique directory-safe
    ``name``, a nonempty ``estimator`` spec, and optional
    ``estimator_options`` (an object, validated by the estimator)."""
    if not isinstance(observers, list):
        raise ValueError(f"{name} must be a list of observer estimators")
    names = set()
    for observer in observers:
        if not isinstance(observer, dict) or not {"name", "estimator"} <= set(observer):
            raise ValueError(f"{name} entries need name and estimator")
        optional = {"estimator_options", "sensor_filters"}
        unknown = set(observer) - {"name", "estimator"} - optional
        if unknown:
            raise ValueError(f"Unknown {name} keys: {', '.join(sorted(unknown))}")
        label = observer["name"]
        if not isinstance(label, str) or not OBSERVER_NAME.match(label):
            raise ValueError(f"{name} name {label!r}: use letters, digits, _ -")
        if label in names or label == "primary":
            raise ValueError(f"{name} names must be unique, not primary: {label!r}")
        names.add(label)
        if not isinstance(observer["estimator"], str) or not observer["estimator"]:
            raise ValueError(f"{name} {label}: estimator must be a nonempty string")
        if not isinstance(observer.get("estimator_options", {}), dict):
            raise ValueError(f"{name} {label}: estimator_options must be an object")
        validate_sensor_filters(
            observer.get("sensor_filters", []), f"{name} {label}: sensor_filters"
        )


# Parts of the state that a controller can take from an estimate.
STATE_PARTS = ("position", "velocity", "attitude", "body_rates")
# Sensors that a controller uses directly when it flies on an estimate.
CONTROL_SENSORS = ("imu", "airspeed")


def validate_estimate_parts(parts: Any, name: str) -> None:
    """A selection of ``STATE_PARTS``, at least one, none twice."""
    if not isinstance(parts, list) or not parts or set(parts) - set(STATE_PARTS):
        raise ValueError(f"{name} must list some of {STATE_PARTS}")
    if len(set(parts)) != len(parts):
        raise ValueError(f"{name} names a part twice")


def validate_sensor_filters(filters: Any, name: str) -> None:
    """Smoothing filters: ``sensor``, ``filter`` (a class), and ``options``."""
    if not isinstance(filters, list):
        raise ValueError(f"{name} must be a list")
    for entry in filters:
        if (
            not isinstance(entry, dict)
            or not {"sensor", "filter"} <= set(entry)
            or set(entry) - {"sensor", "filter", "options"}
        ):
            raise ValueError(f"{name} entries need sensor and filter (and options)")
        if entry["sensor"] not in STREAMS:
            raise ValueError(f"{name}: unknown sensor {entry['sensor']!r}")
        if not isinstance(entry["filter"], str) or not entry["filter"]:
            raise ValueError(f"{name}: filter must be 'package.module:Class'")
        if not isinstance(entry.get("options", {}), dict):
            raise ValueError(f"{name}: options must be an object")


def validate_control_filters(filters: Any, name: str) -> None:
    """As above, only for the sensors a controller uses directly."""
    validate_sensor_filters(filters, name)
    for entry in filters:
        if entry["sensor"] not in CONTROL_SENSORS:
            raise ValueError(f"{name} can only smooth {CONTROL_SENSORS}")


def validate_zones(zones: Any, name: str) -> None:
    """Zones are lists of {min_m, max_m} world boxes with min < max per axis."""
    if not isinstance(zones, list):
        raise ValueError(f"{name} must be a list of zones")
    for zone in zones:
        if not isinstance(zone, dict) or set(zone) != {"min_m", "max_m"}:
            raise ValueError(f"{name} entries require exactly min_m and max_m")
        for corner in ("min_m", "max_m"):
            vector3(zone[corner], f"{name}.{corner}")
        if any(low >= high for low, high in zip(zone["min_m"], zone["max_m"])):
            raise ValueError(f"{name} requires min_m < max_m on every axis")


def validate_motor_fault_events(events: Any, name: str) -> None:
    """Type, rotor index, window, and value range for motor fault events."""
    if not isinstance(events, list):
        raise ValueError(f"{name} must be a list of motor fault events")
    for event in events:
        if not isinstance(event, dict) or event.get("type") not in MOTOR_EVENT_TYPES:
            raise ValueError(
                f"{name} type must be one of {', '.join(MOTOR_EVENT_TYPES)}"
            )
        expected = {"type", "rotor", "start_s", "end_s"}
        if event["type"] != "stop":
            expected.add("value")
        if set(event) != expected:
            raise ValueError(
                f"{name} {event['type']} events require {sorted(expected)}"
            )
        # Upper bound (rotor count) is checked once the layout is known.
        if type(event["rotor"]) is not int or event["rotor"] < 0:
            raise ValueError(f"{name} rotor must be a nonnegative integer")
        _validate_fault_window(event, name)
        if "value" in event:
            _validate_motor_fault_value(event, name)


def _validate_motor_fault_value(event: Settings, name: str) -> None:
    """Remaining fraction of thrust or speed; only partial_thrust may be 0."""
    number(event["value"], name, nonnegative=True)
    upper_ok = event["value"] < 1
    lower_ok = event["value"] > 0 or event["type"] == "partial_thrust"
    if not (upper_ok and lower_ok):
        raise ValueError(
            f"{name} value must be in [0, 1) for partial_thrust, (0, 1) for speed_limit"
        )


def _validate_fault_window(event: Settings, name: str) -> None:
    """Fault start and end in seconds; an ``end_s`` of None means "forever"."""
    number(event["start_s"], name, nonnegative=True)
    if event["end_s"] is not None:
        number(event["end_s"], name, positive=True)
        if event["end_s"] <= event["start_s"]:
            raise ValueError(f"{name} requires end_s > start_s")


def validate_imu_fault_events(events: Any, name: str) -> None:
    """Check type-specific keys, instrument, window, and parameter ranges."""
    if not isinstance(events, list):
        raise ValueError(f"{name} must be a list of fault events")
    for event in events:
        if not isinstance(event, dict) or event.get("type") not in IMU_EVENT_TYPES:
            raise ValueError(
                f"{name} event type must be one of {', '.join(IMU_EVENT_TYPES)}"
            )
        kind = event["type"]
        parameter = {"stuck": {"axes"}, "spikes": {"value", "probability"}}.get(
            kind, {"value"}
        )
        expected = {"type", "instrument", "start_s", "end_s"} | parameter
        if set(event) != expected:
            raise ValueError(f"{name} {kind} events require exactly {sorted(expected)}")
        if event["instrument"] not in INSTRUMENTS:
            raise ValueError(f"{name} instrument must be accel or gyro")
        _validate_fault_window(event, name)
        _validate_fault_parameter(event, kind, name)


def _validate_fault_parameter(event: Settings, kind: str, name: str) -> None:
    """The setting that depends on the fault type (axes, or value)."""
    if kind == "stuck":
        axes = event["axes"]
        if (
            not isinstance(axes, list)
            or len(axes) != 3
            or any(type(a) is not bool for a in axes)
        ):
            raise ValueError(f"{name} stuck axes require three booleans")
        return
    values = event["value"]
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"{name} value requires three numbers")
    for value in values:
        number(value, name, nonnegative=kind in {"noise", "spikes"})
    if kind == "spikes":
        number(event["probability"], name, nonnegative=True)
        if event["probability"] > 1:
            raise ValueError(f"{name} spike probability must be in [0, 1]")


def validate_race_opponents(opponents: Any, name: str) -> None:
    """Drone race opponents: unique names, positive speeds, RGB colours."""
    if not isinstance(opponents, list):
        raise ValueError(f"{name} must be a list")
    names = set()
    for index, entry in enumerate(opponents):
        item = f"{name}[{index}]"
        if not isinstance(entry, dict) or set(entry) != RACE_OPPONENT_KEYS:
            raise ValueError(f"{item} needs exactly {sorted(RACE_OPPONENT_KEYS)}")
        label = entry["name"]
        if not isinstance(label, str) or not label.isidentifier() or label in names:
            raise ValueError(f"{item}: name must be a unique word")
        if label in {"you", "drone", "ground", "terrain", "payload"}:
            raise ValueError(f"{item}: the name {label!r} is already used")
        names.add(label)
        number(entry["speed_mps"], f"{item}.speed_mps", positive=True)
        number(entry["corner_accel_mps2"], f"{item}.corner_accel_mps2", positive=True)
        number(entry["lateral_offset_m"], f"{item}.lateral_offset_m")
        vector3(entry["color"], f"{item}.color", nonnegative=True)
        if max(entry["color"]) > 1:
            raise ValueError(f"{item}.color values must be from 0 to 1")
