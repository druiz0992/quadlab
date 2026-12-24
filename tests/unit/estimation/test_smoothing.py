"""Smoothing filters, partial estimates for control, and IMU-only filters."""

import json
from typing import Any

import numpy as np
import pytest

from robotlab.control.interface import ControlState
from robotlab.core.measurements import EstimatedState, ImuReading, Sample
from robotlab.estimation.examples.imu_low_pass import ImuLowPass
from robotlab.estimation.filter.estimator import FilterEstimator
from robotlab.estimation.smoothing import (
    SmoothedEstimator,
    SmoothingChain,
    with_imu_values,
)
from robotlab.experiments.harness.algorithms import EstimateStateSource
from robotlab.simulation.gazebo.config import load_drone_config
from robotlab.testing.plugins import check_estimator, synthetic_context

LOW_PASS = "robotlab.estimation.examples.imu_low_pass:ImuLowPass"
HERE = __name__


def imu(sequence: int, rate: float, time_ns: int | None = None) -> Sample[ImuReading]:
    stamp = sequence * 5_000_000 if time_ns is None else time_ns
    reading = ImuReading(np.array([0, 0, 9.81]), np.array([rate, 0, 0]))
    return Sample("sensors/imu", sequence, 0, stamp, 1, "drone/imu", reading)


# Smoothing ------------------------------------------------------------------


def test_low_pass_keeps_slow_and_removes_fast_changes():
    filter_ = ImuLowPass(synthetic_context(), {"cutoff_hz": 10})
    times = np.arange(400) * 0.005
    for frequency_hz, low, high in ((1.0, 0.97, 1.0), (80.0, 0.0, 0.2)):
        outputs = []
        for time_s in times:
            rate = np.sin(2 * np.pi * frequency_hz * time_s)
            reading = ImuReading(np.array([0, 0, 9.81]), np.array([rate, 0, 0]))
            smoothed = filter_.apply(reading, round(time_s * 1e9))
            outputs.append(smoothed.angular_rate_rad_s[0])
        assert low <= np.max(np.abs(outputs[200:])) <= high


class Offset:
    """Adds 1 rad/s, to see the order of filters."""

    def __init__(self, context: Any, options: Any) -> None:
        self.factor = options.get("factor", 1.0)

    def apply(self, reading: ImuReading, sim_time_ns: int) -> ImuReading:
        rate = (reading.angular_rate_rad_s + 1.0) * self.factor
        return with_imu_values(reading, reading.specific_force_mps2, rate)


class RejectSpikes:
    def __init__(self, context: Any, options: Any) -> None: ...

    def apply(self, reading: ImuReading, sim_time_ns: int) -> ImuReading | None:
        return None if abs(reading.angular_rate_rad_s[0]) > 10 else reading


class WrongType(RejectSpikes):
    def apply(self, reading: ImuReading, sim_time_ns: int) -> Any:
        return 5.0


def entry(name: str, **options: Any) -> dict[str, Any]:
    return dict(sensor="imu", filter=f"{HERE}:{name}", options=options)


def test_filters_run_in_order_and_leave_the_original_alone():
    chain = SmoothingChain(
        [entry("Offset"), entry("Offset", factor=3)], synthetic_context()
    )
    original = imu(1, 1.0)
    smoothed = chain.apply("imu", original)
    assert smoothed is not None
    assert smoothed.payload.angular_rate_rad_s[0] == 9.0  # ((1 + 1) + 1) · 3
    assert original.payload.angular_rate_rad_s[0] == 1.0
    assert chain.apply("gps", original) is original


def test_thrown_away_readings_leave_no_gap():
    chain = SmoothingChain([entry("RejectSpikes")], synthetic_context())
    results = [chain.apply("imu", imu(i, r)) for i, r in ((1, 0), (2, 99), (3, 0))]
    assert [None if r is None else r.sequence for r in results] == [1, None, 2]
    assert chain.summary() == {"imu": dict(filters=["RejectSpikes"], rejected=1)}


def test_calibrated_readings_are_smoothed_where_they_are_used():
    one, two = np.ones(3), np.full(3, 2.0)
    reading = ImuReading(one, one, two, two)
    changed = with_imu_values(reading, one * 5, one * 6)
    assert changed.best_angular_rate_rad_s[0] == 6
    assert changed.angular_rate_rad_s[0] == 1  # the raw value stays


@pytest.mark.parametrize(
    "filters, message",
    [
        ([dict(sensor="baro", filter=LOW_PASS)], "switched off"),
        ([dict(sensor="imu", filter="nowhere:X")], "Cannot import"),
        ([dict(sensor="imu", filter=f"{HERE}:entry")], "apply|argument"),
    ],
)
def test_wrong_filters_are_rejected(filters, message):
    with pytest.raises((ValueError, TypeError), match=message):
        SmoothingChain(filters, synthetic_context())


def test_a_filter_must_keep_the_type_of_reading():
    chain = SmoothingChain([entry("WrongType")], synthetic_context())
    with pytest.raises(ValueError, match="returned float, not ImuReading"):
        chain.apply("imu", imu(1, 0.0))


def test_an_estimator_with_smoothing_still_follows_the_rules():
    def build(context: Any, options: Any) -> SmoothedEstimator:
        inner = FilterEstimator(context, options)
        return SmoothedEstimator(
            inner, SmoothingChain([dict(sensor="imu", filter=LOW_PASS)], context)
        )

    example = "robotlab.estimation.examples.imu_gps_filter:ImuGpsFilter"
    check_estimator(build, {"filter": example})


# Flying on a part of the estimate -------------------------------------------


def truth() -> ControlState:
    level = np.array([0.0, 0.0, 0.0, 1.0])
    return ControlState(0, np.full(3, 1.0), np.full(3, 2.0), level, np.full(3, 3.0))


def attitude_only() -> Sample[EstimatedState]:
    turned = np.array([0.0, 0.0, 1.0, 0.0])
    payload = EstimatedState(quaternion_xyzw=turned)
    return Sample("algorithms/x/state", 1, 0, 5_000_000, 1, "local_enu", payload)


def test_only_the_chosen_parts_come_from_the_estimate():
    chain = SmoothingChain([entry("Offset")], synthetic_context())
    source = EstimateStateSource((0, 0, 0, 1), 0.1, ["attitude", "body_rates"], chain)
    source.on_delivered("imu", imu(1, 4.0))
    state = source.state(5_000_000, attitude_only(), truth())
    assert state is not None and state.source == "mixed"
    assert state.position_m[0] == 1.0 and state.velocity_world_mps[0] == 2.0
    assert state.quaternion_xyzw[2] == 1.0
    assert state.body_rates_rad_s[0] == 5.0  # 4 from the gyro, smoothed by +1


def test_missing_parts_are_named():
    source = EstimateStateSource((0, 0, 0, 1), 0.1)
    source.on_delivered("imu", imu(1, 0.0))
    with pytest.raises(ValueError, match="needs position, velocity"):
        source.state(5_000_000, attitude_only(), truth())


@pytest.mark.parametrize(
    "algorithms, message",
    [
        ({"control_estimate_parts": []}, "must list some of"),
        ({"control_estimate_parts": ["attitude", "attitude"]}, "twice"),
        ({"sensor_filters": {"estimator": [{"sensor": "imu"}]}}, "need sensor and"),
        (
            {"sensor_filters": {"estimator": [{"sensor": "nose", "filter": "a:B"}]}},
            "unknown sensor",
        ),
        (
            {"sensor_filters": {"control": [{"sensor": "gps", "filter": "a:B"}]}},
            "can only smooth",
        ),
        (
            {"sensor_filters": {"control": [{"sensor": "imu", "filter": "a:B"}]}},
            "has no effect",
        ),
    ],
)
def test_wrong_settings_are_rejected(tmp_path, algorithms, message):
    path = tmp_path / "layer.json"
    path.write_text(json.dumps({"algorithms": algorithms}))
    with pytest.raises(ValueError, match=message):
        load_drone_config(str(path))


# Filters with only an IMU ----------------------------------------------------


class ImuOnly:
    corrects_itself = True

    def __init__(self, options: Any) -> None: ...

    def predict_imu(self, imu: Any, dt_s: float) -> None: ...

    def state(self) -> EstimatedState:
        return EstimatedState(quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]))


class Uncorrected(ImuOnly):
    corrects_itself = False


def test_a_filter_may_correct_itself_but_must_say_so():
    estimator = FilterEstimator(synthetic_context(), {"filter": f"{HERE}:ImuOnly"})
    assert estimator.inputs == ("imu",)
    for sequence in range(1, 4):
        estimator.on_sample("imu", imu(sequence, 0.0))
    assert estimator.latest() is not None
    with pytest.raises(ValueError, match="corrects_itself = True"):
        FilterEstimator(synthetic_context(), {"filter": f"{HERE}:Uncorrected"})
