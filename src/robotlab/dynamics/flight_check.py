"""Does a model move like the robot did in a recorded flight or drive?

The flight is cut into short windows. In each, the model starts in the true
state and gets the true inputs. At the end, its change is compared with the
real change, for each state and axis. Short windows matter: over a long time
even a good model drifts away.

For each axis there are three numbers over all windows: ``change_rms`` (how
much it really changed), ``error_rms`` (how far the model was off), and
``correlation`` (+1: moves together, −1: moves the opposite way, which
usually means a wrong sign). The change of a quaternion is a rotation vector
in body axes (rad).
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from .model import DynamicsModel

Array = NDArray[np.float64]
# The model explains the change well if at most this fraction is left over.
GOOD_ERROR_FRACTION = 0.2
WRONG_SIGN_CORRELATION = -0.5
# An axis that changes less than this fraction of the state's largest axis
# says nothing about the model.
STILL_FRACTION = 0.05


@dataclass(frozen=True)
class FlightSignals:
    """What really happened: ``values[name]`` has one row per time (s).

    Times increase. An input's row k holds from time k to k + 1.
    """

    time_s: Array
    values: Mapping[str, Array]

    def __post_init__(self) -> None:
        if len(self.time_s) < 2 or np.any(np.diff(self.time_s) <= 0):
            raise ValueError("A flight needs at least two increasing times")
        for name, rows in self.values.items():
            if rows.ndim != 2 or len(rows) != len(self.time_s):
                raise ValueError(f"{name!r} needs one row per time")


@dataclass(frozen=True)
class AxisCheck:
    """The result for one axis of one state (module docs)."""

    state: str
    axis: int
    change_rms: float
    error_rms: float
    correlation: float
    verdict: str


def check_model(
    model: DynamicsModel, flight: FlightSignals, window_s: float = 0.1
) -> list[AxisCheck]:
    """Compare ``model`` with ``flight`` in windows of about ``window_s``.

    Raises ValueError if the flight lacks a part of the model, or is shorter
    than three windows.
    """
    _require_signals(model, flight)
    samples = max(1, round(window_s / float(np.median(np.diff(flight.time_s)))))
    starts = range(0, len(flight.time_s) - samples, samples)
    if len(starts) < 3:
        raise ValueError(f"The flight is too short for windows of {window_s} s")
    real: dict[str, list[Array]] = {name: [] for name in model.states}
    predicted: dict[str, list[Array]] = {name: [] for name in model.states}
    for start in starts:
        end_state = model.split(_predict(model, flight, start, samples))
        for name in model.states:
            rows = flight.values[name]
            turning = name in model.quaternions
            before, after = rows[start], rows[start + samples]
            real[name].append(_change(before, after, turning))
            predicted[name].append(_change(before, end_state[name], turning))
    return [
        check
        for name in model.states
        for check in _axes(name, np.array(real[name]), np.array(predicted[name]))
    ]


def _require_signals(model: DynamicsModel, flight: FlightSignals) -> None:
    for name, size in {**model.states, **model.inputs}.items():
        rows = flight.values.get(name)
        if rows is None:
            raise ValueError(
                f"The flight has no {name!r}. Use these names in the model: "
                f"{sorted(flight.values)}"
            )
        if rows.shape[1] != size:
            raise ValueError(
                f"{name!r} has {rows.shape[1]} values in the flight, but {size} "
                "in the model"
            )


def _predict(
    model: DynamicsModel, flight: FlightSignals, start: int, samples: int
) -> Array:
    """The model's state after ``samples`` intervals from the true state."""
    x = model.state(**{name: flight.values[name][start] for name in model.states})
    for k in range(start, start + samples):
        u = model.input(**{name: flight.values[name][k] for name in model.inputs})
        x = model.step(x, u, round(float(flight.time_s[k + 1] - flight.time_s[k]), 9))
    return x


def _change(before: Array, after: Array, quaternion: bool) -> Array:
    if not quaternion:
        return after - before
    turn = Rotation.from_quat(before).inv() * Rotation.from_quat(after)
    return np.asarray(turn.as_rotvec(), float)


def _axes(name: str, real: Array, predicted: Array) -> list[AxisCheck]:
    change = np.sqrt(np.mean(real**2, axis=0))
    error = np.sqrt(np.mean((predicted - real) ** 2, axis=0))
    checks = []
    for axis in range(real.shape[1]):
        correlation = _correlation(real[:, axis], predicted[:, axis])
        still = change[axis] <= max(STILL_FRACTION * change.max(), 1e-9)
        checks.append(
            AxisCheck(
                name,
                axis,
                float(change[axis]),
                float(error[axis]),
                correlation,
                _verdict(error[axis] / max(change[axis], 1e-12), correlation, still),
            )
        )
    return checks


def _correlation(real: Array, predicted: Array) -> float:
    """Of the values themselves, not of their distance from the mean: a
    constant change in the right direction also counts. 0 if one is zero."""
    size = float(np.linalg.norm(real) * np.linalg.norm(predicted))
    return float(real @ predicted) / size if size > 0 else 0.0


def _verdict(error_fraction: float, correlation: float, still: bool) -> str:
    if still:
        return "hardly moved"
    if error_fraction <= GOOD_ERROR_FRACTION:
        return "good"
    if correlation < WRONG_SIGN_CORRELATION:
        return "wrong sign?"
    return "inaccurate"
