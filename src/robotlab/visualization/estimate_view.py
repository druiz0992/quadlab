"""The estimator's output in Rerun: a pink body, its path, and error graphs.

Only for looking at. The truth is used to draw the error, never to help the
estimator.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .path_view import PathView
from .rerun_stream import RerunStream

# The 3D body moves at most this often (Hz); the graphs keep every estimate.
BODY_RATE_HZ = 50.0
# Truth samples kept for matching with estimates of the same time.
TRUTH_SAMPLES = 4096


class EstimateView:
    """Draws estimates and compares each with the truth of the same time."""

    def __init__(self, stream: RerunStream) -> None:
        self._stream = stream
        self._path = PathView(stream, "world/ekf_path", [230, 80, 180])
        self._truth: dict[int, NDArray[np.float64]] = {}
        self._body_at_s: float | None = None

    def add_truth(self, sim_time_ns: int, position_m: NDArray[np.float64]) -> None:
        """Remember the true position (m, world) at ``sim_time_ns``."""
        self._truth[sim_time_ns] = position_m.copy()
        if len(self._truth) > TRUTH_SAMPLES:
            del self._truth[next(iter(self._truth))]

    def log(self, sample: Any) -> None:
        """Show one estimate at its own time.

        A partial estimate shows what it contains. Without an attitude the
        body is drawn level; without a position it is drawn at the true
        position.
        """
        state, stream = sample.payload, self._stream
        stream.set_time(sample.sim_time_ns * 1e-9)
        truth = self._truth.get(sample.sim_time_ns)
        anchor = state.position_m if state.position_m is not None else truth
        if anchor is not None and self._body_due():
            self._move_body(anchor, state.quaternion_xyzw)
        if state.position_m is not None:
            self._log_position(state.position_m, truth)
        if state.velocity_mps is not None:
            stream.scalar(
                "estimation/speed_mps", float(np.linalg.norm(state.velocity_mps))
            )

    def finish(self) -> None:
        """Draw the path up to the last estimate."""
        self._path.draw()

    def _body_due(self) -> bool:
        if self._body_at_s is None:
            return True
        # Half a microsecond absorbs rounding of the times.
        return self._stream.time_s - self._body_at_s >= 1 / BODY_RATE_HZ - 5e-7

    def _move_body(
        self,
        position_m: NDArray[np.float64],
        quaternion_xyzw: NDArray[np.float64] | None,
    ) -> None:
        rr = self._stream.rr
        if self._body_at_s is None:  # the shape itself never changes
            box = rr.Boxes3D(
                half_sizes=[[0.20, 0.20, 0.05]], colors=[230, 80, 180, 160]
            )
            self._stream.log("world/ekf/body", box, static=True)
        self._body_at_s = self._stream.time_s
        level = [0, 0, 0, 1]
        pose = rr.Transform3D(
            translation=position_m,
            quaternion=level if quaternion_xyzw is None else quaternion_xyzw,
        )
        self._stream.log("world/ekf", pose)

    def _log_position(
        self, position_m: NDArray[np.float64], truth: NDArray[np.float64] | None
    ) -> None:
        self._path.add(position_m)
        self._stream.vector("estimation/position", position_m)
        if truth is not None:
            self._stream.vector("estimation/truth_position", truth)
            error = float(np.linalg.norm(position_m - truth))
            self._stream.scalar("estimation/position_error_m", error)
