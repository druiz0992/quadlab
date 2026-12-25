"""Tilt filter: which way is up, from a gyro and an accelerometer.

A walking robot's balance policy needs the direction of gravity in its trunk
axes, not its position. The accelerometer alone measures that direction only
when the trunk is not accelerating; the gyro alone drifts. This complementary
filter (Mahony, Hamel and Pflimlin, "Nonlinear complementary filters on the
special orthogonal group", IEEE TAC 2008) combines them:

- integrate the gyro rate (minus its estimated bias) to turn the attitude;
- compare the "up" direction the attitude predicts with the one the
  accelerometer measures, and turn the attitude towards the measurement at
  ``tilt_gain_per_s`` (rad/s per radian of disagreement). The measurement is
  the specific force smoothed over ``accel_time_constant_s``: a walking
  robot's single readings jump with every footstep (3 to 40 m/s² on the
  Microduck), but over a short time its acceleration averages out and the
  mean points up. Smoothing is done in world axes (rotated with the current
  estimate), so the trunk's own turning does not smear it;
- slowly learn the gyro bias from the same disagreement
  (``bias_gain_per_s2``);
- trust the smoothed reading less while it is far from 1 g: the weight
  falls linearly from 1 to 0 as ``| |f| − g |`` reaches
  ``accel_trust_band_mps2``.

Yaw (heading) is not observable from gravity: it is left to the gyro and
drifts, which does not change the direction of gravity. The first reading
within half the trust band of 1 g sets the initial tilt, with zero yaw; until
then there is no estimate (a robot dropped onto the floor first reads nearly
zero). Starting as early as possible matters more than starting exactly:
until it starts, a policy falls back to the raw accelerometer, which is worse.
For the first ``startup_s`` after the start the filter converges faster: the
gain is multiplied by ``startup_gain_factor`` and smoothing is off, because
the start reading (on the Microduck, during landing) can be 20–30° off.

Frames and units: readings are in the trunk's body axes (rotate sensor
readings with the IMU mount first); the specific force is m/s² (+9.81 up at
rest), rates rad/s; the attitude is a body-to-world quaternion (x, y, z, w),
world z up. Times are integer simulation nanoseconds; a reading that is not
newer than the previous one is skipped and counted.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

GRAVITY_MPS2 = 9.81
UP = np.array([0.0, 0.0, 1.0])
# Chosen on the Microduck walking with velstand (docs/9_bipeds.md): slower
# gains or shorter smoothing let it fall.
DEFAULTS: dict[str, float] = dict(
    tilt_gain_per_s=5.0,
    bias_gain_per_s2=0.05,
    accel_trust_band_mps2=5.0,
    accel_time_constant_s=0.3,
    startup_s=0.5,
    startup_gain_factor=4.0,
)


@dataclass(frozen=True)
class AttitudeEstimate:
    """The filter's attitude at ``sim_time_ns`` (body-to-world, x y z w) and
    its gyro bias estimate (rad/s, body axes)."""

    sim_time_ns: int
    quaternion_xyzw: NDArray[np.float64]
    gyro_bias_rad_s: NDArray[np.float64]


class TiltFilter:
    """Complementary attitude filter (see module docs).

    ``settings`` overrides ``DEFAULTS``; unknown keys, negative gains or a
    non-positive trust band raise ValueError.
    """

    def __init__(self, settings: Mapping[str, Any] | None = None) -> None:
        options = {**DEFAULTS, **(settings or {})}
        unknown = set(options) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"attitude filter: unknown settings {sorted(unknown)}")
        for key, value in options.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"attitude filter: {key} must be a nonnegative number")
        if options["accel_trust_band_mps2"] <= 0:
            raise ValueError("attitude filter: accel_trust_band_mps2 must be positive")
        self.tilt_gain_per_s = float(options["tilt_gain_per_s"])
        self.bias_gain_per_s2 = float(options["bias_gain_per_s2"])
        self.trust_band_mps2 = float(options["accel_trust_band_mps2"])
        self.time_constant_s = float(options["accel_time_constant_s"])
        self.startup_ns = round(float(options["startup_s"]) * 1e9)
        self.startup_gain_factor = float(options["startup_gain_factor"])
        self.start_ns: int | None = None
        # Smoothed specific force, world axes (m/s²).
        self.mean_force_world = np.zeros(3)
        self.attitude: Rotation | None = None
        self.gyro_bias_rad_s = np.zeros(3)
        self.previous_ns: int | None = None
        self.updates = 0
        self.skipped = 0
        self.waiting = 0  # readings refused for starting (far from 1 g)

    def update(
        self,
        sim_time_ns: int,
        angular_rate_rad_s: ArrayLike,
        specific_force_mps2: ArrayLike,
    ) -> AttitudeEstimate | None:
        """Take one IMU reading (body axes); the new estimate, or None while
        no reading close enough to 1 g has started the filter."""
        rate = np.asarray(angular_rate_rad_s, dtype=float)
        force = np.asarray(specific_force_mps2, dtype=float)
        if self.previous_ns is not None and sim_time_ns <= self.previous_ns:
            self.skipped += 1
            return self.latest()
        if self.attitude is None:
            norm = float(np.linalg.norm(force))
            if abs(norm - GRAVITY_MPS2) <= self.trust_band_mps2 / 2:
                self.attitude = _tilt_from(force)
                self.previous_ns = sim_time_ns
                self.start_ns = sim_time_ns
                if self.attitude is not None:
                    self.mean_force_world = self.attitude.apply(force)
            else:
                self.waiting += 1
            return self.latest()
        assert self.previous_ns is not None
        dt_s = (sim_time_ns - self.previous_ns) * 1e-9
        self.previous_ns = sim_time_ns
        starting = self.start_ns is not None and (
            sim_time_ns - self.start_ns < self.startup_ns
        )
        self._smooth(force, dt_s, starting)
        correction = self._correction()
        gain = self.tilt_gain_per_s * (self.startup_gain_factor if starting else 1.0)
        if not starting:
            # A fast start must not wind the bias estimate up.
            self.gyro_bias_rad_s -= self.bias_gain_per_s2 * correction * dt_s
        turn = rate - self.gyro_bias_rad_s + gain * correction
        # Body rates: the increment is applied on the body side of R.
        self.attitude = self.attitude * Rotation.from_rotvec(turn * dt_s)
        self.updates += 1
        return self.latest()

    def _smooth(self, force: NDArray[np.float64], dt_s: float, starting: bool) -> None:
        """First-order low-pass of the specific force in world axes (none
        during start-up)."""
        assert self.attitude is not None
        world = self.attitude.apply(force)
        if starting or self.time_constant_s == 0.0:
            self.mean_force_world = world
            return
        blend = 1.0 - math.exp(-dt_s / self.time_constant_s)
        self.mean_force_world += blend * (world - self.mean_force_world)

    def _correction(self) -> NDArray[np.float64]:
        """Rotation (body axes, rad) that turns the predicted up direction
        towards the smoothed measured one, weighted by how close its
        magnitude is to 1 g."""
        assert self.attitude is not None
        force = self.attitude.inv().apply(self.mean_force_world)
        norm = float(np.linalg.norm(force))
        weight = max(0.0, 1.0 - abs(norm - GRAVITY_MPS2) / self.trust_band_mps2)
        if norm == 0.0 or weight == 0.0:
            return np.zeros(3)
        measured_up = force / norm
        predicted_up = self.attitude.inv().apply(UP)
        # The body-frame up vector moves as v̇ = v × ω, so adding a × v to ω
        # turns v towards a (a × v is perpendicular to both).
        return weight * np.cross(measured_up, predicted_up)

    def latest(self) -> AttitudeEstimate | None:
        """The current estimate, or None before the first usable reading."""
        if self.attitude is None or self.previous_ns is None:
            return None
        return AttitudeEstimate(
            self.previous_ns, self.attitude.as_quat(), self.gyro_bias_rad_s.copy()
        )

    def summary(self) -> dict[str, Any]:
        """Settings, counts and the final bias, as plain JSON data."""
        return dict(
            tilt_gain_per_s=self.tilt_gain_per_s,
            bias_gain_per_s2=self.bias_gain_per_s2,
            accel_trust_band_mps2=self.trust_band_mps2,
            accel_time_constant_s=self.time_constant_s,
            startup_s=self.startup_ns * 1e-9,
            startup_gain_factor=self.startup_gain_factor,
            updates=self.updates,
            skipped_old_readings=self.skipped,
            readings_before_start=self.waiting,
            gyro_bias_rad_s=self.gyro_bias_rad_s.tolist(),
        )


def _tilt_from(force: NDArray[np.float64]) -> Rotation | None:
    """Body-to-world attitude with the measured up direction mapped to world
    up and zero yaw; None for a zero or non-finite reading."""
    norm = float(np.linalg.norm(force))
    if not math.isfinite(norm) or norm == 0.0:
        return None
    rotation, _ = Rotation.align_vectors([UP], [force / norm])
    # align_vectors picks some heading; remove it so yaw starts at zero.
    yaw = rotation.as_euler("ZYX")[0]
    return Rotation.from_euler("z", -yaw) * rotation


def tilt_error_deg(estimate_xyzw: ArrayLike, true_xyzw: ArrayLike) -> float:
    """Angle (degrees) between the up directions two attitudes give in body
    axes: the tilt error, ignoring yaw."""
    estimated = Rotation.from_quat(estimate_xyzw).inv().apply(UP)
    true = Rotation.from_quat(true_xyzw).inv().apply(UP)
    cosine = float(np.clip(np.dot(estimated, true), -1.0, 1.0))
    return math.degrees(math.acos(cosine))
