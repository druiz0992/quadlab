"""The closed line that race opponents fly, and how fast they fly it.

The line is a smooth curve through the centre of every gate. Two extra points,
just before and after each gate, make it cross the gate at a right angle.

The speed is limited in two ways:

- in a curve with radius r: v ≤ √(a · r), with ``corner_accel_mps2`` a;
- before a curve it must brake in time: v² ≤ v_next² + 2 · a_brake · distance.

These opponents are moving targets, not simulated aircraft: they have no
motors and no controller.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from ..core.gates import Gate

SAMPLE_SPACING_M = 0.25
# Distance of the extra points before and after a gate (m).
STRAIGHT_M = 2.0


@dataclass(frozen=True)
class LinePoint:
    """The line at one place: position (m), direction, and speed limit (m/s)."""

    position_m: NDArray[np.float64]
    direction: NDArray[np.float64]
    speed_mps: float


class RacingLine:
    """See module docs. ``lateral_offset_m`` shifts the line to the left, so
    that several opponents do not fly on top of each other."""

    def __init__(
        self,
        gates: Sequence[Gate],
        speed_mps: float,
        corner_accel_mps2: float,
        lateral_offset_m: float = 0.0,
    ) -> None:
        points = _line_points(gates, lateral_offset_m)
        steps = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        self._points = points
        self._s = np.concatenate(([0.0], np.cumsum(steps)))
        self.length_m = float(self._s[-1])
        ahead, behind = np.roll(points, -1, axis=0), np.roll(points, 1, axis=0)
        chord = ahead - behind
        self._directions = chord / np.linalg.norm(chord, axis=1)[:, None]
        bend = np.linalg.norm(ahead - 2 * points + behind, axis=1)
        curvature = bend / np.maximum(steps, 1e-6) ** 2
        corner = np.sqrt(corner_accel_mps2 / np.maximum(curvature, 1e-6))
        self._speeds = _with_braking(
            np.minimum(corner, speed_mps), steps, corner_accel_mps2
        )

    def at(self, distance_m: float) -> LinePoint:
        """The line ``distance_m`` after its start; it repeats every lap."""
        index = self._index(distance_m)
        return LinePoint(
            self._points[index], self._directions[index], float(self._speeds[index])
        )

    def nearest(
        self,
        position_m: NDArray[np.float64],
        around_m: float | None = None,
        window_m: float = 6.0,
    ) -> float:
        """Distance along the line of its point nearest to ``position_m``.

        With ``around_m`` it searches only ``window_m`` before and after that
        place, so it never jumps to another part of the course; the result
        then continues counting over the laps.
        """
        if around_m is None:
            gaps = np.linalg.norm(self._points - position_m, axis=1)
            return float(self._s[int(np.argmin(gaps))])
        reach = round(window_m / SAMPLE_SPACING_M)
        offsets = np.arange(-reach, reach + 1) * SAMPLE_SPACING_M
        indices = [self._index(around_m + offset) for offset in offsets]
        gaps = np.linalg.norm(self._points[indices] - position_m, axis=1)
        return around_m + float(offsets[int(np.argmin(gaps))])

    def _index(self, distance_m: float) -> int:
        wrapped = distance_m % self.length_m
        return int(np.searchsorted(self._s, wrapped, side="right") - 1) % len(
            self._points
        )


def _line_points(gates: Sequence[Gate], offset_m: float) -> NDArray[np.float64]:
    """Evenly spaced points on the closed curve through the gates (n×3)."""
    knots = []
    for gate in gates:
        forward = gate.forward
        left = np.array([-forward[1], forward[0], 0.0])
        centre = np.asarray(gate.position_m) + offset_m * left
        knots += [centre - STRAIGHT_M * forward, centre, centre + STRAIGHT_M * forward]
    closed = np.vstack([*knots, knots[0]])
    chords = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    if np.any(chords < 1e-6):
        raise ValueError("race gates are too close together")
    parameter = np.concatenate(([0.0], np.cumsum(chords)))
    curve = CubicSpline(parameter, closed, bc_type="periodic")
    fine = curve(np.linspace(0.0, parameter[-1], 20 * len(closed) * 4))
    lengths = np.linalg.norm(np.diff(fine, axis=0), axis=1)
    travelled = np.concatenate(([0.0], np.cumsum(lengths)))
    count = max(8, round(travelled[-1] / SAMPLE_SPACING_M))
    even = np.linspace(0.0, travelled[-1], count, endpoint=False)
    return np.column_stack([np.interp(even, travelled, fine[:, i]) for i in range(3)])


def _with_braking(
    speeds: NDArray[np.float64], steps: NDArray[np.float64], brake_mps2: float
) -> NDArray[np.float64]:
    """Lower ``speeds`` so that every slow place can be reached by braking."""
    result = speeds.copy()
    # Twice around, so that braking also works across the start of the line.
    for index in reversed(range(2 * len(result))):
        here, ahead = index % len(result), (index + 1) % len(result)
        reachable = np.sqrt(result[ahead] ** 2 + 2 * brake_mps2 * steps[here])
        result[here] = min(result[here], reachable)
    return result
