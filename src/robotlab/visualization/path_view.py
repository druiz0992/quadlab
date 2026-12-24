"""The line a vehicle leaves behind in the 3D view."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .rerun_stream import RerunStream

# The whole line is sent again at every redraw, so redraw it only this often.
# Redrawing every 5 samples took over 2 s of a 40 s flight with a 200 Hz EKF.
PATH_PERIOD_SIM_S = 0.2


class PathView:
    """Collects positions and redraws the line now and then.

    ``positions`` keeps every position; the drawn line has at most 2,000
    points (``display_path``).
    """

    def __init__(self, stream: RerunStream, path: str, color: list[int]) -> None:
        self.positions: list[NDArray[np.float64]] = []
        self._stream, self._path, self._color = stream, path, color
        self._drawn_at_s: float | None = None
        self._drawn_points = 0

    def add(self, position_m: NDArray[np.float64]) -> None:
        """Add a position (m, world) at the stream's current time."""
        self.positions.append(position_m.copy())
        now = self._stream.time_s
        if self._drawn_at_s is None:
            self._drawn_at_s = now  # a single point is no line yet
        elif now - self._drawn_at_s >= PATH_PERIOD_SIM_S:
            self.draw()

    def draw(self) -> None:
        """Draw the line up to the latest position, if there is a new one."""
        if len(self.positions) in (0, self._drawn_points):
            return
        self._drawn_at_s = self._stream.time_s
        self._drawn_points = len(self.positions)
        line = self._stream.rr.LineStrips3D(
            [display_path(self.positions)], colors=self._color
        )
        self._stream.log(self._path, line)


def display_path(positions: list[Any], max_vertices: int = 2000) -> list[Any]:
    """Bound viewer serialization work while retaining the start and latest point.

    Full-resolution positions remain in the recorder and telemetry files.
    """
    stride = max(1, (len(positions) - 1 + max_vertices - 2) // (max_vertices - 1))
    vertices = positions[::stride]
    if positions and (len(positions) - 1) % stride:
        vertices.append(positions[-1])
    return vertices
