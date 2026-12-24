"""Late readings in FilterNode: the result must equal the on-time result."""

import threading
from typing import Any

import numpy as np
import pytest

from robotlab.core.measurements import GpsReading, ImuReading
from robotlab.estimation.filter import FilterNode
from robotlab.estimation.gps_imu_ekf import GpsImuEkf
from robotlab.sensors.bus.streams import Publisher

MS = 1_000_000
REFERENCE = GpsReading(40, -3, 650)
Event = tuple[int, str, Any]  # measured at (ms), kind, payload


def _events() -> list[Event]:
    """0.6 s of 250 Hz IMU, plus GPS fixes every 50 ms between IMU times."""
    rng = np.random.default_rng(3)
    events: list[Event] = [
        (t, "imu", ImuReading(rng.normal([0, 0, 9.81], 0.3), rng.normal(0, 0.1, 3)))
        for t in range(0, 600, 4)
    ]
    for t in range(50, 600, 50):
        fix = GpsReading(40 + rng.normal() * 1e-6, -3 + rng.normal() * 1e-6, 650.2)
        events.append((t + 1, "gps", fix))
    return sorted(events, key=lambda e: e[0])


def _node(**options: Any) -> FilterNode:
    ekf = GpsImuEkf(
        position_m=[0, 0, 0],
        velocity_mps=[0, 0, 0],
        quaternion_xyzw=[0, 0, 0, 1],
        initial_covariance=np.eye(15) * 0.1,
    )
    return FilterNode(
        ekf,
        name="test",
        gps_reference=REFERENCE,
        converter_options=dict(gps_std_m=[0.5] * 3, use_receiver_gps_accuracy=False),
        **options,
    )


def _run(node: FilterNode, events: list[Event], delay_ms: dict[str, int]) -> list[Any]:
    """Deliver ``events`` with a delay per kind; returns the GPS outcomes."""
    imu = Publisher("imu", ImuReading, frame_id="drone/imu")
    gps = Publisher("gps", GpsReading, frame_id="wgs84")
    outcomes = []
    for t, kind, payload in sorted(events, key=lambda e: e[0] + delay_ms.get(e[1], 0)):
        if kind == "imu":
            node.on_driver(imu.publish(payload, sim_time_ns=t * MS))
        else:
            sample = gps.publish(payload, sim_time_ns=t * MS)
            outcomes.append(node.on_measurement("gps", sample))
    return outcomes


@pytest.mark.parametrize("delay_ms", [{"gps": 40}, {"gps": 130}, {"imu": 5}])
def test_late_readings_give_the_on_time_result(delay_ms: dict[str, int]) -> None:
    # Leave out the last fixes, which would not have arrived by the end.
    events = [e for e in _events() if e[1] == "imu" or e[0] < 420]
    on_time, late = _node(), _node()
    expected = _run(on_time, events, {})
    outcomes = _run(late, events, delay_ms)
    np.testing.assert_array_equal(late.filter.position, on_time.filter.position)
    np.testing.assert_array_equal(late.filter.P, on_time.filter.P)
    assert late.rejected_timing == {"gps": 0}
    # Each correction is counted once, however often it was used again.
    assert late.filter.accepted_gps == on_time.filter.accepted_gps == len(outcomes)
    if "gps" in delay_ms:
        for ours, theirs in zip(outcomes, expected, strict=True):
            assert ours.innovation.nis == pytest.approx(theirs.innovation.nis)
            assert ours.estimate.sim_time_ns > theirs.estimate.sim_time_ns


def test_too_late_measurement_is_counted_and_changes_nothing() -> None:
    node, reference = _node(max_late_s=0.03), _node(max_late_s=0.03)
    outcomes = _run(node, _events(), {"gps": 40})
    _run(reference, [e for e in _events() if e[1] == "imu"], {})
    assert not any(outcome.used for outcome in outcomes)
    assert node.rejected_timing["gps"] == len(outcomes)
    np.testing.assert_array_equal(node.filter.position, reference.filter.position)


def test_too_late_imu_is_an_error_that_names_the_setting() -> None:
    with pytest.raises(ValueError, match="too late.*max_late_s"):
        _run(_node(max_late_s=0.0), _events(), {"imu": 5})


def test_measurement_older_than_the_first_imu_reading_is_dropped() -> None:
    node = _node()
    gps = Publisher("gps", GpsReading, frame_id="wgs84")
    imu = Publisher("imu", ImuReading, frame_id="drone/imu")
    level = ImuReading(np.array([0, 0, 9.81]), np.zeros(3))
    node.on_driver(imu.publish(level, sim_time_ns=20 * MS))
    outcome = node.on_measurement("gps", gps.publish(REFERENCE, sim_time_ns=10 * MS))
    assert not outcome.used and node.rejected_timing["gps"] == 1


def test_filter_that_cannot_be_copied_is_explained() -> None:
    node = _node()
    node.filter.lock = threading.Lock()
    with pytest.raises(ValueError, match='can\'t be copied.*"max_late_s": 0'):
        _run(node, _events(), {})
    allowed = _node(max_late_s=0.0)
    allowed.filter.lock = threading.Lock()
    _run(allowed, _events(), {})


@pytest.mark.parametrize("value", [-0.1, float("inf"), float("nan")])
def test_max_late_must_be_a_real_duration(value: float) -> None:
    with pytest.raises(ValueError, match="max_late_s"):
        _node(max_late_s=value)
