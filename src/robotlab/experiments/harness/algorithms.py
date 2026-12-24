"""Load estimator/controller plug-ins and connect them to the sensor bus.

``algorithms.estimator`` and ``algorithms.controller`` name a class as
``"package.module:Class"`` or a built-in alias (``BUILTIN_ESTIMATORS``,
``BUILTIN_CONTROLLERS``, plus ``gps_imu_ekf``: the ``filter`` estimator
running ``GpsImuEkf``, see ``gps_imu_ekf_options``); "" means no estimator
and the built-in manual controller. Plug-ins are constructed as ``cls(context, options)`` (see
estimation/interface.py and control/interface.py). Built-ins receive their
existing configuration sections as options (``ekf``, ``controller``) unless
options are given.

The runner dispatches bus samples to the estimator serially on the mission
thread, in delivery order, then to the ``algorithms.observers`` estimators
(observers.py), which never drive control. ``EstimateStateSource`` turns the latest estimate
into the controller's state when ``control_state_source`` is "estimate":
position, velocity, and attitude from the estimate; body rates from the
latest delivered gyro sample (rotated by the declared IMU mount) minus the
estimated gyro bias (raw rates when the estimator has none). A partial
estimate without position, velocity, or attitude cannot drive control
(``ValueError``). If the estimate is older than ``max_estimate_age_s`` at
a control tick, ``StaleEstimate`` is raised and the mission stops thrust.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ...control.interface import ControlState, RotorController
from ...core.algorithms import (
    AlgorithmContext,
    DebugLog,
    SensorDescription,
    ignore_debug,
)
from ...core.camera import CameraCalibration
from ...core.gates import GateCourse
from ...core.loading import load_object
from ...core.measurements import EstimatedState, GpsReading, Sample
from ...core.vehicle import DroneProperties
from ...core.track import Track
from ...core.wheeled_vehicle import WheeledProperties
from ...estimation.interface import Innovation, StateEstimator
from ...sensors.bus import STREAMS, SensorBus
from ...estimation.smoothing import SmoothedEstimator, SmoothingChain
from ...simulation.gazebo.config.entries import STATE_PARTS
from .algorithm_errors import building, calling
from .observers import ObserverSet, build_observers

BUILTIN_ESTIMATORS = {
    # Any RecursiveFilter: estimator_options.filter = "package.module:Class".
    "filter": "robotlab.estimation.filter.estimator:FilterEstimator",
}
# ``gps_imu_ekf`` is ``filter`` with this filter (gps_imu_ekf_options).
GPS_IMU_EKF_FILTER = "robotlab.estimation.gps_imu_ekf.ekf:GpsImuEkf.from_options"
# ``ekf`` section keys for the measurement converter, not the filter.
GPS_IMU_EKF_CONVERTER_KEYS = ("gps_std_m", "use_receiver_gps_accuracy")
BUILTIN_CONTROLLERS = {
    "manual": "robotlab.control.manual:ManualRotorController",
    # Three replaceable parts (control/cascade.py).
    "cascaded": "robotlab.control.cascade:CascadedController",
}
# Sensors whose configuration has a mount (others are body-frame products).
MOUNTED = ("imu", "gps", "baro", "magnetometer", "rangefinder", "camera")


class StaleEstimate(RuntimeError):
    """The controller's estimated state is older than allowed."""


def load_class(spec: str, builtins: Mapping[str, str]) -> type:
    """Import ``package.module:Class`` (or a built-in alias); explicit errors."""
    return load_object(builtins.get(spec, spec))


def build_context(
    settings: Mapping[str, Any],
    vehicle: DroneProperties,
    gps_reference: GpsReading,
    kinds: tuple[str, ...],
    log: DebugLog = ignore_debug,
    wheeled: WheeledProperties | None = None,
    track: Track | None = None,
    course: GateCourse | None = None,
) -> AlgorithmContext:
    """Context from configuration only: sensor frames, rates, and mounts.

    ``log`` backs ``context.log`` (the plug-ins' debug channel); ``wheeled``
    is the nominal wheeled vehicle of rover, car, and tractor runs.
    """
    sensors = settings["sensors"]
    descriptions = {}
    for kind in kinds:
        section = sensors.get(kind, {})
        mount = section.get("mount") if kind in MOUNTED else None
        quaternion, position = (0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0)
        if mount is not None:
            quaternion = tuple(
                Rotation.from_euler(
                    "xyz", mount["rotation_deg"], degrees=True
                ).as_quat()
            )
            position = tuple(mount["position_m"])
        calibration = section.get("calibration")
        descriptions[kind] = SensorDescription(
            kind,
            STREAMS[kind][1],
            section.get("rate_hz"),
            position,
            quaternion,
            calibration if calibration and calibration.get("enabled") else None,
            CameraCalibration.from_settings(section) if kind == "camera" else None,
        )
    return AlgorithmContext(
        gps_reference,
        vehicle,
        descriptions,
        log=log,
        wheeled=wheeled,
        track=track,
        course=course,
    )


def build_estimator(
    settings: Mapping[str, Any], context: AlgorithmContext
) -> StateEstimator | None:
    """The primary estimator (``algorithms.estimator``), or None."""
    algorithms = settings["algorithms"]
    if not algorithms["estimator"]:
        return None
    estimator = build_named_estimator(
        settings, algorithms["estimator"], algorithms["estimator_options"], context
    )
    return smoothed(estimator, algorithms["sensor_filters"]["estimator"], context)


def smoothed(
    estimator: StateEstimator,
    filters: Sequence[Mapping[str, Any]],
    context: AlgorithmContext,
) -> StateEstimator:
    """``estimator`` behind the smoothing ``filters``, if there are any."""
    if not filters:
        return estimator
    return SmoothedEstimator(estimator, SmoothingChain(filters, context))


def build_named_estimator(
    settings: Mapping[str, Any],
    spec: str,
    options: Mapping[str, Any],
    context: AlgorithmContext,
) -> StateEstimator:
    """Estimator ``spec`` with ``options`` (``gps_imu_ekf`` without options
    uses the ``ekf`` section); ValueError for an invalid plug-in or one that
    needs disabled sensors."""
    if spec == "gps_imu_ekf":
        imu = context.sensors.get("imu")
        calibration = None if imu is None else imu.calibration
        options = gps_imu_ekf_options(options or settings["ekf"], calibration)
        spec = "filter"
    with building("estimator", spec):
        estimator = load_class(spec, BUILTIN_ESTIMATORS)(context, options)
    if not isinstance(estimator, StateEstimator):
        raise ValueError(f"{spec} does not implement StateEstimator")
    missing = set(estimator.inputs) - set(context.sensors)
    if missing:
        raise ValueError(f"{spec} needs disabled sensors: {sorted(missing)}")
    return estimator


def gps_imu_ekf_options(
    ekf: Mapping[str, Any], imu_calibration: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """``filter`` estimator options running ``GpsImuEkf`` from an ``ekf``
    section: converter keys stay top-level, the rest are filter options.

    An enabled IMU calibration (``imu_calibration``) declares the remaining
    bias uncertainty (``filter_*_bias_std``), which replaces the section's
    initial bias standard deviations; without one the section is used as is.
    """
    filter_options = {
        k: v for k, v in ekf.items() if k not in GPS_IMU_EKF_CONVERTER_KEYS
    }
    for source, target in (
        ("filter_accel_bias_std_mps2", "initial_accel_bias_std_mps2"),
        ("filter_gyro_bias_std_rad_s", "initial_gyro_bias_std_rad_s"),
    ):
        if imu_calibration and imu_calibration.get(source) is not None:
            filter_options[target] = imu_calibration[source]
    converter = {k: ekf[k] for k in GPS_IMU_EKF_CONVERTER_KEYS if k in ekf}
    return dict(
        filter=GPS_IMU_EKF_FILTER,
        filter_options=filter_options,
        name="gps_imu_ekf",
        **converter,
    )


def build_controller(
    settings: Mapping[str, Any], context: AlgorithmContext
) -> RotorController:
    algorithms = settings["algorithms"]
    spec = algorithms["controller"] or "manual"
    options = algorithms["controller_options"]
    if spec == "manual" and not options:
        options = settings["controller"]
    if spec == "cascaded":
        options = {"gains": settings["controller"], **options}
    with building("controller", spec):
        controller = load_class(spec, BUILTIN_CONTROLLERS)(context, options)
    if not isinstance(controller, RotorController):
        raise ValueError(f"{spec} does not implement RotorController")
    return controller


class AlgorithmRunner:
    """Deliver bus samples to the estimator; collect estimates and NIS.

    ``observers`` (observers.py) get every delivery after the primary.
    """

    def __init__(
        self,
        bus: SensorBus,
        estimator: StateEstimator | None,
        observers: ObserverSet | None = None,
    ) -> None:
        self.bus = bus
        self.estimator = estimator
        self.observers = observers
        self._inputs = set(estimator.inputs) if estimator is not None else set()
        self._last_estimate: Sample[EstimatedState] | None = None
        self.handler_errors = 0

    def advance(
        self, now_ns: int
    ) -> tuple[
        list[tuple[str, Sample]], list[Sample[EstimatedState]], list[Innovation]
    ]:
        """Release due samples; return (delivered, new estimates, innovations)."""
        delivered = self.bus.advance(now_ns)
        estimates: list[Sample[EstimatedState]] = []
        if self.estimator is None:
            self._observe(delivered)
            return delivered, estimates, []
        for kind, sample in delivered:
            if kind not in self._inputs:
                continue
            with calling("estimator", self.estimator, now_ns, kind=kind, sample=sample):
                self.estimator.on_sample(kind, sample)
                latest = self.estimator.latest()
            if latest is not None and latest is not self._last_estimate:
                estimates.append(latest)
                self._last_estimate = latest
        innovations = self.estimator.drain_innovations()
        self._observe(delivered)
        return delivered, estimates, innovations

    def _observe(self, delivered: list[tuple[str, Sample]]) -> None:
        if self.observers is not None and delivered:
            self.observers.deliver(delivered)

    @property
    def latest_estimate(self) -> Sample[EstimatedState] | None:
        return self._last_estimate


class AgeStatistics:
    """Mean and largest age of the data the controller used."""

    def __init__(self) -> None:
        self.count = 0
        self.max_ms = 0.0
        self._sum_ms = 0.0

    def add(self, age_ns: int) -> None:
        age_ms = age_ns * 1e-6
        self.count += 1
        self.max_ms = max(self.max_ms, age_ms)
        self._sum_ms += age_ms

    def summary(self) -> dict[str, float] | None:
        """``mean`` and ``max`` in ms; None before the first use."""
        if self.count == 0:
            return None
        return dict(mean=self._sum_ms / self.count, max=self.max_ms)


class EstimateStateSource:
    """Controller state from the estimator (see module docs)."""

    def __init__(
        self,
        imu_mount_xyzw: tuple[float, ...],
        max_age_s: float,
        parts: Sequence[str] = STATE_PARTS,
        smoothing: SmoothingChain | None = None,
    ) -> None:
        """``parts`` come from the estimate, the others from the truth;
        ``smoothing`` changes the gyro and airspeed readings used here."""
        self.parts = tuple(parts)
        self.smoothing = smoothing
        self._imu_rotation = Rotation.from_quat(imu_mount_xyzw)
        self._max_age_ns = round(max_age_s * 1e9)
        self._gyro_body: NDArray[np.float64] | None = None
        self._airspeed: float | None = None
        self._gyro_time_ns = 0
        self.estimate_age = AgeStatistics()
        self.gyro_age = AgeStatistics()

    def on_delivered(self, kind: str, sample: Sample) -> None:
        """Keep the newest gyro and airspeed readings, smoothed if configured."""
        if kind not in ("imu", "airspeed"):
            return
        smoothed = (
            sample if self.smoothing is None else self.smoothing.apply(kind, sample)
        )
        if smoothed is None:
            return  # thrown away: keep the previous reading
        sample = smoothed
        if kind == "imu":
            self._gyro_time_ns = sample.sim_time_ns
            self._gyro_body = self._imu_rotation.apply(
                sample.payload.best_angular_rate_rad_s
            )
        elif kind == "airspeed":
            self._airspeed = sample.payload.indicated_airspeed_mps

    def state(
        self,
        now_ns: int,
        estimate: Sample[EstimatedState] | None,
        truth: ControlState | None = None,
    ) -> ControlState | None:
        """State at ``now_ns``; None before the first estimate (start-up).
        ``truth`` supplies the parts that should not come from the estimate."""
        if estimate is None or (self._gyro_body is None and "body_rates" in self.parts):
            return None
        age = now_ns - estimate.sim_time_ns
        self.estimate_age.add(age)
        if "body_rates" in self.parts:
            self.gyro_age.add(now_ns - self._gyro_time_ns)
        if age > self._max_age_ns:
            raise StaleEstimate(
                f"Estimate is {age * 1e-6:.1f} ms old at a control tick "
                f"(limit {self._max_age_ns * 1e-6:.1f} ms)"
            )
        estimated = self._estimated_parts(estimate.payload)
        if set(self.parts) == set(STATE_PARTS):
            source = "estimate"
        elif truth is None:
            raise ValueError("control_estimate_parts needs the true state as well")
        else:
            source, estimated = "mixed", {**_state_parts(truth), **estimated}
        return ControlState(
            now_ns,
            estimated["position"],
            estimated["velocity"],
            estimated["attitude"],
            estimated["body_rates"],
            source=source,
            airspeed_mps=self._airspeed,
        )

    def _estimated_parts(self, x: EstimatedState) -> dict[str, NDArray[np.float64]]:
        """The configured parts; ValueError if the estimator lacks one."""
        blocks = dict(
            position=x.position_m, velocity=x.velocity_mps, attitude=x.quaternion_xyzw
        )
        missing = [p for p in self.parts if p in blocks and blocks[p] is None]
        if missing:
            raise ValueError(
                f"Flying on the estimate needs {', '.join(missing)}, but the "
                f"estimator provides {list(x.blocks)}. List only what it "
                "provides in algorithms.control_estimate_parts"
            )
        parts = {
            name: np.array(value)
            for name, value in blocks.items()
            if name in self.parts and value is not None
        }
        if "body_rates" in self.parts and self._gyro_body is not None:
            # Without a gyro-bias estimate the controller gets the raw rates.
            bias = 0.0 if x.gyro_bias_rad_s is None else x.gyro_bias_rad_s
            parts["body_rates"] = self._gyro_body - bias
        return parts


def _state_parts(state: ControlState) -> dict[str, NDArray[np.float64]]:
    return dict(
        position=state.position_m,
        velocity=state.velocity_world_mps,
        attitude=state.quaternion_xyzw,
        body_rates=state.body_rates_rad_s,
    )


@dataclass(frozen=True)
class AlgorithmStack:
    """The plug-ins of one run and how they are wired.

    ``bus`` and ``runner`` exist only with an estimator or observers;
    ``estimate_source`` only when the controller flies on the estimate;
    ``controller`` only in rotor-thrust mode; ``observers`` only when
    ``algorithms.observers`` lists any (attach them to the run's outputs
    and evaluation before the first delivery).
    """

    context: AlgorithmContext
    estimator: StateEstimator | None
    bus: SensorBus | None
    runner: AlgorithmRunner | None
    estimate_source: EstimateStateSource | None
    controller: RotorController | None
    observers: ObserverSet | None = None


def build_algorithm_stack(
    settings: Mapping[str, Any],
    vehicle: DroneProperties,
    reference: GpsReading,
    bus_kinds: tuple[str, ...],
    *,
    rotor_mode: bool,
    log: DebugLog = ignore_debug,
    need_bus: bool = False,
    wheeled: WheeledProperties | None = None,
    track: Track | None = None,
    course: GateCourse | None = None,
) -> AlgorithmStack:
    """Context, estimator, sensor bus, runner, state source, and controller.

    Algorithms see configuration-derived context only, never truth. The bus
    exists with an estimator, or when ``need_bus`` (recording for replay).
    """
    algorithms = settings["algorithms"]
    context = build_context(
        settings, vehicle, reference, bus_kinds, log, wheeled, track, course
    )
    estimator = build_estimator(settings, context)
    observers = build_observers(
        settings,
        context,
        lambda entry, own: smoothed(
            build_named_estimator(
                settings, entry["estimator"], entry.get("estimator_options", {}), own
            ),
            entry.get("sensor_filters", []),
            own,
        ),
    )
    bus = (
        SensorBus(settings["sensor_timing"], bus_kinds)
        if estimator or observers or need_bus
        else None
    )
    runner = AlgorithmRunner(bus, estimator, observers) if bus is not None else None
    estimate_source = (
        EstimateStateSource(
            context.sensors["imu"].mount_quaternion_xyzw,
            algorithms["max_estimate_age_s"],
            algorithms["control_estimate_parts"],
            SmoothingChain(algorithms["sensor_filters"]["control"], context),
        )
        if algorithms["control_state_source"] == "estimate"
        else None
    )
    controller = build_controller(settings, context) if rotor_mode else None
    return AlgorithmStack(
        context, estimator, bus, runner, estimate_source, controller, observers
    )
