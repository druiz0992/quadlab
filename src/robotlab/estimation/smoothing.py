"""Smoothing: change sensor readings before an algorithm gets them.

A *smoothing filter* works on one sensor: readings in, readings out. Examples:
a low-pass filter against vibration, a notch filter at the propeller's
frequency, or one that throws away outliers. (A *state estimator* is something
else: it combines sensors into a position or attitude.)

Settings choose the filters, and who gets the smoothed readings::

    "algorithms": {"sensor_filters": {
        "estimator": [{"sensor": "imu", "filter": "mypkg.smooth:MyLowPass",
                       "options": {"cutoff_hz": 60}}],
        "control": [{"sensor": "imu", "filter": "mypkg.smooth:MyNotch"}]}}

- ``estimator``: the main estimator. Observers have their own list.
- ``control``: the gyro and airspeed that the controller uses when it flies on
  an estimate.

Several filters for one sensor run in the order of the list. Each user gets
its own copies, so they never influence each other, and recordings always
contain the original readings.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..core.algorithms import AlgorithmContext
from ..core.loading import load_object
from ..core.measurements import EstimatedState, ImuReading, Sample
from .interface import Innovation, StateEstimator


@runtime_checkable
class SmoothingFilter(Protocol):
    """Built as ``cls(context, options)``. Keep its memory in ``self``."""

    def apply(self, reading: Any, sim_time_ns: int) -> Any | None:
        """The changed reading, of the same type, or None to throw it away.

        ``reading`` is the sensor's payload, such as ``ImuReading``, and
        ``sim_time_ns`` the time of measurement. Never change it in place.
        """


def with_imu_values(
    reading: ImuReading,
    specific_force_mps2: NDArray[np.float64],
    angular_rate_rad_s: NDArray[np.float64],
) -> ImuReading:
    """``reading`` with new values, where the algorithms will look for them:
    in the calibrated fields if there is a calibration, else in the raw ones."""
    if reading.calibrated_angular_rate_rad_s is None:
        return replace(
            reading,
            specific_force_mps2=specific_force_mps2,
            angular_rate_rad_s=angular_rate_rad_s,
        )
    return replace(
        reading,
        calibrated_specific_force_mps2=specific_force_mps2,
        calibrated_angular_rate_rad_s=angular_rate_rad_s,
    )


class SmoothingChain:
    """The filters of one user, by sensor (see module docs).

    ``entries`` is the list from the settings. Raises ValueError for a sensor
    that is switched off, or a class without ``apply``.
    """

    def __init__(
        self, entries: Sequence[Mapping[str, Any]], context: AlgorithmContext
    ) -> None:
        self._filters: dict[str, list[SmoothingFilter]] = {}
        self._sequence: dict[str, int] = {}
        self.rejected: dict[str, int] = {}
        for entry in entries:
            sensor, spec = entry["sensor"], entry["filter"]
            if sensor not in context.sensors:
                raise ValueError(f"{spec} smooths {sensor}, which is switched off")
            filter_ = load_object(spec)(context, entry.get("options", {}))
            if not isinstance(filter_, SmoothingFilter):
                raise ValueError(f"{spec} does not implement SmoothingFilter (apply)")
            self._filters.setdefault(sensor, []).append(filter_)
            self.rejected[sensor] = 0

    def apply(self, kind: str, sample: Sample[Any]) -> Sample[Any] | None:
        """The smoothed sample, or None if a filter threw it away. Samples of
        sensors without a filter are returned unchanged."""
        filters = self._filters.get(kind)
        if filters is None:
            return sample
        reading = sample.payload
        for filter_ in filters:
            reading = filter_.apply(reading, sample.sim_time_ns)
            if reading is None:
                self.rejected[kind] += 1
                return None
            if not isinstance(reading, type(sample.payload)):
                raise ValueError(
                    f"{type(filter_).__name__}.apply returned "
                    f"{type(reading).__name__}, not {type(sample.payload).__name__}"
                )
        # Number them again: a gap would look like a lost message.
        self._sequence[kind] = self._sequence.get(kind, 0) + 1
        return replace(sample, payload=reading, sequence=self._sequence[kind])

    def summary(self) -> dict[str, Any]:
        """Filter names and thrown-away readings, per sensor."""
        return {
            sensor: dict(
                filters=[type(f).__name__ for f in filters],
                rejected=self.rejected[sensor],
            )
            for sensor, filters in self._filters.items()
        }


class SmoothedEstimator:
    """An estimator that gets smoothed readings."""

    def __init__(self, estimator: StateEstimator, chain: SmoothingChain) -> None:
        self.estimator, self.chain = estimator, chain
        self.inputs: tuple[str, ...] = estimator.inputs

    def on_sample(self, kind: str, sample: Sample[Any]) -> None:
        smoothed = self.chain.apply(kind, sample)
        if smoothed is not None:
            self.estimator.on_sample(kind, smoothed)

    def latest(self) -> Sample[EstimatedState] | None:
        return self.estimator.latest()

    def drain_innovations(self) -> list[Innovation]:
        return self.estimator.drain_innovations()

    def summary(self) -> dict[str, Any]:
        return dict(self.estimator.summary(), sensor_filters=self.chain.summary())
