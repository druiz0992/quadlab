"""IMU tilt filter (estimation/attitude.py) on synthetic readings."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robotlab.estimation.attitude import UP, TiltFilter, tilt_error_deg

STEP_NS = 4_000_000  # 250 Hz


def at_rest(attitude: Rotation) -> np.ndarray:
    """Specific force (body axes) of a body at rest with this attitude."""
    return attitude.inv().apply(UP * 9.81)


def run(filter_: TiltFilter, readings: int, rate: list[float], force: np.ndarray):
    """Feed the same reading `readings` times at 250 Hz; the last estimate."""
    estimate = None
    for k in range(readings):
        estimate = filter_.update(k * STEP_NS, rate, force)
    return estimate


def test_starts_from_gravity_with_zero_yaw() -> None:
    truth = Rotation.from_euler("xyz", [20, -10, 35], degrees=True)
    estimate = TiltFilter().update(0, [0, 0, 0], at_rest(truth))
    assert estimate is not None
    assert tilt_error_deg(estimate.quaternion_xyzw, truth.as_quat()) < 1e-9
    yaw = Rotation.from_quat(estimate.quaternion_xyzw).as_euler("ZYX")[0]
    assert yaw == pytest.approx(0.0, abs=1e-9)


def test_waits_for_a_reading_near_one_g() -> None:
    filter_ = TiltFilter()
    assert filter_.update(0, [0, 0, 0], [0.5, 0.0, 0.2]) is None  # dropped
    assert filter_.update(STEP_NS, [0, 0, 0], [0, 0, 25.0]) is None  # impact
    assert filter_.update(2 * STEP_NS, [0, 0, 0], [0, 0, 9.81]) is not None
    assert filter_.summary()["readings_before_start"] == 2


def test_a_wrong_start_converges_to_the_measured_tilt() -> None:
    truth = Rotation.from_euler("xy", [8, -5], degrees=True)
    filter_ = TiltFilter()
    filter_.update(0, [0, 0, 0], at_rest(Rotation.from_euler("x", 20, degrees=True)))
    estimate = None
    for k in range(1, 1001):  # 4 s
        estimate = filter_.update(k * STEP_NS, [0, 0, 0], at_rest(truth))
    assert estimate is not None
    assert tilt_error_deg(estimate.quaternion_xyzw, truth.as_quat()) < 0.5


def test_gyro_turns_the_attitude_and_bias_is_learned() -> None:
    # Turning about world z only: tilt stays level, yaw follows the gyro.
    filter_ = TiltFilter({"tilt_gain_per_s": 0.0, "startup_s": 0.0})
    estimate = run(filter_, 251, [0, 0, 0.5], np.array([0, 0, 9.81]))
    assert estimate is not None
    yaw = Rotation.from_quat(estimate.quaternion_xyzw).as_euler("ZYX")[0]
    assert yaw == pytest.approx(0.5, abs=1e-6)  # 0.5 rad/s for 1 s
    # A constant gyro bias on a level, still body: the tilt correction keeps
    # it level (an unlearned bias b leaves about b / tilt gain = 0.23° here),
    # and the bias is learned slowly, in the right direction.
    biased = TiltFilter()
    estimate = run(biased, 25_001, [0.02, 0, 0], np.array([0, 0, 9.81]))
    assert estimate is not None
    assert 0.01 < estimate.gyro_bias_rad_s[0] < 0.02
    assert tilt_error_deg(estimate.quaternion_xyzw, [0, 0, 0, 1]) < 0.25


def test_accelerating_readings_are_trusted_less() -> None:
    # A level body shaken by random sideways accelerations (4 m/s² per
    # reading): smoothing averages them out, so the tilt stays near level.
    filter_ = TiltFilter()
    rng = np.random.default_rng(1)
    errors = []
    for k in range(2500):  # 10 s
        shake = rng.normal(0, 4.0, 3) * [1, 1, 0]
        estimate = filter_.update(k * STEP_NS, [0, 0, 0], [0, 0, 9.81] + shake)
        assert estimate is not None
        errors.append(tilt_error_deg(estimate.quaternion_xyzw, [0, 0, 0, 1]))
    assert np.median(errors[-1250:]) < 3.0


def test_old_readings_are_skipped_and_settings_checked() -> None:
    filter_ = TiltFilter()
    first = filter_.update(10, [0, 0, 0], [0, 0, 9.81])
    again = filter_.update(10, [1.0, 0, 0], [0, 0, 9.81])
    assert again is not None and first is not None
    np.testing.assert_array_equal(again.quaternion_xyzw, first.quaternion_xyzw)
    assert filter_.summary()["skipped_old_readings"] == 1
    with pytest.raises(ValueError, match="unknown"):
        TiltFilter({"gain": 1.0})
    with pytest.raises(ValueError, match="nonnegative"):
        TiltFilter({"tilt_gain_per_s": -1.0})
    with pytest.raises(ValueError, match="positive"):
        TiltFilter({"accel_trust_band_mps2": 0.0})
