"""Race course made of gates (scene key ``race``), for drone races.

A gate is a rectangular opening that is flown through in one direction. The
order of the list is the order to fly, and the last gate is the finish line:
passing it completes a lap. World axes, metres; ``yaw_deg`` is the flying
direction, counterclockwise from +x.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

GATE_KEYS = {"position_m", "yaw_deg", "width_m", "height_m"}


@dataclass(frozen=True)
class Gate:
    """One opening. ``position_m`` is its centre."""

    position_m: tuple[float, float, float]
    yaw_deg: float
    width_m: float
    height_m: float

    @property
    def forward(self) -> NDArray[np.float64]:
        """Unit vector in the flying direction."""
        yaw = math.radians(self.yaw_deg)
        return np.array([math.cos(yaw), math.sin(yaw), 0.0])

    def crossing(self, before_m: ArrayLike, after_m: ArrayLike) -> "Crossing | None":
        """How the straight move from ``before_m`` to ``after_m`` crosses the
        gate's plane in the flying direction, or None if it does not."""
        start, end = np.asarray(before_m, float), np.asarray(after_m, float)
        centre, forward = np.asarray(self.position_m), self.forward
        d0, d1 = float((start - centre) @ forward), float((end - centre) @ forward)
        if not d0 < 0 <= d1:
            return None
        fraction = -d0 / (d1 - d0)
        offset = start + fraction * (end - start) - centre
        sideways = float(offset @ np.array([-forward[1], forward[0], 0.0]))
        inside = (
            abs(sideways) <= self.width_m / 2 and abs(offset[2]) <= self.height_m / 2
        )
        return Crossing(fraction, inside, math.hypot(sideways, float(offset[2])))


@dataclass(frozen=True)
class Crossing:
    """``fraction`` of the move (0 to 1) at the gate's plane, whether it was
    ``inside`` the opening, and the distance from the centre (m)."""

    fraction: float
    inside: bool
    miss_distance_m: float


@dataclass(frozen=True)
class GateCourse:
    """The gates in flying order, and the opponents' start positions (m)."""

    gates: tuple[Gate, ...]
    grid_m: tuple[tuple[float, float, float], ...] = ()

    @classmethod
    def from_scene(cls, scene: Mapping[str, Any]) -> "GateCourse | None":
        """The scene's ``race`` section, or None without one. Raises
        ValueError with the reason for an invalid one."""
        race = scene.get("race")
        if race is None:
            return None
        if not isinstance(race, Mapping) or not {"gates"} <= set(race) <= {
            "gates",
            "grid_m",
        }:
            raise ValueError("race needs gates, and optionally grid_m")
        gates = tuple(_gate(entry, i) for i, entry in enumerate(race["gates"], 1))
        if len(gates) < 3:
            raise ValueError("race needs at least three gates")
        grid = tuple(_point(p, "race.grid_m") for p in race.get("grid_m", []))
        return cls(gates, grid)


def _gate(entry: Any, number: int) -> Gate:
    name = f"race gate {number}"
    if not isinstance(entry, Mapping) or set(entry) != GATE_KEYS:
        raise ValueError(f"{name} needs exactly {sorted(GATE_KEYS)}")
    yaw, width, height = (
        _finite(entry[key], f"{name}: {key}")
        for key in ("yaw_deg", "width_m", "height_m")
    )
    if width <= 0 or height <= 0:
        raise ValueError(f"{name}: width_m and height_m must be positive")
    position = _point(entry["position_m"], f"{name}: position_m")
    if position[2] < height / 2:
        raise ValueError(f"{name}: the opening reaches below the ground")
    return Gate(position, yaw, width, height)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _point(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} needs x, y, z")
    x, y, z = (_finite(v, name) for v in value)
    return x, y, z
