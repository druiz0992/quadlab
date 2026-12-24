"""Read finished runs, and compare them in one picture (``robotlab-plot``).

Uses files that every run writes: ``telemetry.jsonl`` (true motion),
``commands.jsonl`` (wanted position and rotor thrust), and, with an
estimator, ``estimates.jsonl``. Cars also have ``track.json``: the line to
follow, from the race track or the route. MuJoCo runs (bipeds) name the columns of
``telemetry.jsonl`` differently; both are read. What a run does not have is left out: cars
have no wanted position at each moment, for example.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ...core.track import Track
from ...visualization.flight_plots import (
    ERROR,
    ESTIMATE,
    LINE,
    SPEED,
    STEER,
    THRUST,
    TILT,
    TIME_GRAPHS,
    Curve,
    FlightCurves,
    draw_flights,
)

Array = NDArray[np.float64]
# Speed is averaged over this time, to hide the steps of the recording.
SPEED_WINDOW_S = 0.05
# Comparing positions with a long line is slow, so not every sample is used.
LINE_INTERVAL_S = 0.02


@dataclass(frozen=True)
class TimeRange:
    """The part of a run to look at (simulation time, s; ends included)."""

    start_s: float = 0.0
    end_s: float = float("inf")

    def __post_init__(self) -> None:
        if not self.start_s < self.end_s:
            raise ValueError("The start time must be before the end time")

    def contains(self, time_s: Array) -> NDArray[np.bool_]:
        return (time_s >= self.start_s) & (time_s <= self.end_s)


def plot_runs(runs: Sequence[Path], output: Path, shown: TimeRange) -> str:
    """Save the picture of ``runs`` as ``output`` and return a table.

    The file ending chooses the format (png, svg, pdf). Raises ValueError for
    a folder without a recorded flight, or too many runs.
    """
    flights = [
        load_curves(run, name, shown) for run, name in zip(runs, run_names(runs))
    ]
    figure = draw_flights(flights)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    return table(flights)


def run_names(runs: Sequence[Path]) -> list[str]:
    """The folder names, with as many parent folders as needed to differ."""
    paths = [run.resolve() for run in runs]
    if len(set(paths)) != len(paths):
        raise ValueError("The same run is given twice")
    parts = 1
    while True:
        names = ["/".join(path.parts[-parts:]) for path in paths]
        if len(set(names)) == len(names):
            return names
        parts += 1


def load_curves(run: Path, name: str, shown: TimeRange) -> FlightCurves:
    """The curves of one run within ``shown``."""
    telemetry = _rows(run / "telemetry.jsonl")
    if not telemetry:
        raise ValueError(f"{run} has no telemetry.jsonl with a recorded flight")
    time, position, attitude = _motion(telemetry)
    curves = {TILT: Curve(time, _tilt_deg(attitude))}
    commands = _rows(run / "commands.jsonl")
    line = _track(run)
    if line is not None:
        curves[LINE] = _line_distance(time, position, line)
    wanted = _wanted(time, commands)
    if wanted is not None:
        curves[ERROR] = Curve(time, np.linalg.norm(position - wanted, axis=1))
    thrusts = [row for row in commands if row.get("thrust_n")]
    if thrusts:
        curves[THRUST] = Curve(
            np.array([row["time"] for row in thrusts], float),
            np.array([max(row["thrust_n"]) for row in thrusts], float),
        )
    else:
        curves.update(_driving(time, position, commands))
    estimate = _estimate_error(time, position, _rows(run / "estimates.jsonl"))
    if estimate is not None:
        curves[ESTIMATE] = estimate
    inside = shown.contains(time)
    if not inside.any():
        raise ValueError(f"{run} has nothing in the chosen time range")
    return FlightCurves(
        name=name,
        path_m=position[inside, :2],
        wanted_path_m=_wanted_path(wanted, line, inside),
        over_time=_within(curves, shown),
        max_rotor_thrust_n=_rotor_limit(run),
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    """The lines of a .jsonl file; empty if there is no such file."""
    if not path.is_file():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def _motion(telemetry: list[dict[str, Any]]) -> tuple[Array, Array, Rotation]:
    """Time (s), position (m), and attitude from a Gazebo or MuJoCo run."""
    if "sim_time_ns" in telemetry[0]:  # MuJoCo
        time = np.array([row["sim_time_ns"] for row in telemetry], float) * 1e-9
        position, quaternion = "position_m", "quaternion_xyzw"
    else:
        time = np.array([row["time"] for row in telemetry], float)
        position, quaternion = "position", "quaternion"
    return (
        time,
        np.array([row[position] for row in telemetry], float),
        Rotation.from_quat([row[quaternion] for row in telemetry]),
    )


def _tilt_deg(attitude: Rotation) -> Array:
    """Angle between the robot's own up and the world's up."""
    up = attitude.apply([0.0, 0.0, 1.0])
    return np.degrees(np.arccos(np.clip(up[:, 2], -1, 1)))


def _wanted(time_s: Array, commands: list[dict[str, Any]]) -> Array | None:
    """Wanted position at each time, or None. NaN before the first command
    and after the last one."""
    rows = [row for row in commands if row.get("target") is not None]
    if not rows:
        return None
    at = np.array([row["time"] for row in rows], float)
    targets = np.array([row["target"] for row in rows], float)
    axes = [np.interp(time_s, at, axis, np.nan, np.nan) for axis in targets.T]
    return np.stack(axes, axis=1)


def _track(run: Path) -> Track | None:
    path = run / "track.json"
    if not path.is_file():
        return None
    return Track.from_scene({"track": json.loads(path.read_text())})


def _wanted_path(
    wanted: Array | None, line: Track | None, inside: NDArray[np.bool_]
) -> Array | None:
    """The dashed line in the path graph: the mission, else the track."""
    if wanted is not None:
        return wanted[inside, :2]
    return None if line is None else line.points


def _line_distance(time_s: Array, position: Array, line: Track) -> Curve:
    """Distance to the nearest point of the line, seen from above."""
    slots = np.floor((time_s - time_s[0]) / LINE_INTERVAL_S + 1e-6)
    rows = np.flatnonzero(np.diff(slots, prepend=-1))
    parts = np.array_split(rows, len(rows) // 1000 + 1)  # to save memory
    distance = [np.abs(line.project(position[part, :2]).lateral_m) for part in parts]
    return Curve(time_s[rows], np.concatenate(distance))


def _driving(
    time_s: Array, position: Array, commands: list[dict[str, Any]]
) -> dict[str, Curve]:
    """Speed over the ground, and the steering the controller asked for (the
    front left wheel; + is left), for robots without rotors."""
    curves = {}
    half = SPEED_WINDOW_S / 2
    middle = time_s[(time_s >= time_s[0] + half) & (time_s <= time_s[-1] - half)]
    if len(middle):
        moved = [
            np.interp(middle + half, time_s, axis)
            - np.interp(middle - half, time_s, axis)
            for axis in position[:, :2].T
        ]
        curves[SPEED] = Curve(middle, np.hypot(*moved) / SPEED_WINDOW_S)
    steering = [row for row in commands if row.get("steer_angle_rad")]
    angles = np.array([row["steer_angle_rad"][0] for row in steering], float)
    if np.any(angles):  # skid-steered robots never turn a wheel
        at = np.array([row["time"] for row in steering], float)
        curves[STEER] = Curve(at, np.degrees(angles))
    return curves


def _estimate_error(
    time_s: Array, position: Array, estimates: list[dict[str, Any]]
) -> Curve | None:
    """Distance from the estimated to the true position, or None."""
    rows = [row for row in estimates if row["position_m"] is not None]
    at = np.array([row["sim_time_ns"] for row in rows], float) * 1e-9
    known = (at >= time_s[0]) & (at <= time_s[-1])
    if not known.any():
        return None
    estimated = np.array([row["position_m"] for row in rows], float)[known]
    true = np.stack([np.interp(at[known], time_s, axis) for axis in position.T], axis=1)
    return Curve(at[known], np.linalg.norm(estimated - true, axis=1))


def _rotor_limit(run: Path) -> float | None:
    path = run / "drone-resolved.json"
    if not path.is_file():
        return None
    limit = json.loads(path.read_text()).get("derived", {}).get("max_rotor_thrust_n")
    return None if limit is None else float(limit)


def _within(curves: dict[str, Curve], shown: TimeRange) -> dict[str, Curve]:
    kept = {}
    for name, curve in curves.items():
        inside = shown.contains(curve.time_s) & np.isfinite(curve.values)
        if inside.any():
            kept[name] = Curve(curve.time_s[inside], curve.values[inside])
    return kept


def table(flights: Sequence[FlightCurves]) -> str:
    """Typical (root mean square) and largest value of every curve."""
    width = max(len(f.name) for f in flights) + 2
    lines = [f"{'':<27}{'run':<{width}}{'typical':>9}{'largest':>9}"]
    for graph in TIME_GRAPHS:
        title = graph
        for flight in flights:
            if graph not in flight.over_time:
                continue
            values = flight.over_time[graph].values
            typical = float(np.sqrt(np.mean(values**2)))
            lines.append(
                f"{title:<27}{flight.name:<{width}}{typical:>9.3f}{np.abs(values).max():>9.3f}"
            )
            title = ""
    return "\n".join(lines)
