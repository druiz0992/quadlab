"""Export a recorded run (``replay.jsonl``) as a EuRoC (ASL) sequence.

EuRoC is the folder layout of ETH's EuRoC MAV datasets, which visual and
visual-inertial odometry tools read (VINS-Fusion, ORB-SLAM3, FusionLab's
``import-euroc``). A run recorded with ``algorithms.record_bus: "all"`` and
a camera becomes, in a new directory:

    mav0/cam0/sensor.yaml, data.csv, data/<t_ns>.png   images (RGB, as recorded)
    mav0/imu0/sensor.yaml, data.csv                     raw IMU readings
    mav0/state_groundtruth_estimate0/data.csv           true IMU pose and biases
    mav0/robotlab.json                                  what EuRoC cannot say

Frames, as EuRoC defines them: the body frame B is the IMU's sensor frame.
cam0's ``T_BS`` is the camera's optical frame (z forward, x right, y down)
in B, from ``extrinsics(camera, imu, source_optical=True)``; imu0's is the
identity. Ground truth rows are T_world_B: position (m), quaternion
w, x, y, z, world velocity (m/s), then the effective gyro and accelerometer
biases in sensor axes (rad/s, m/s²) that the run scores estimators against.

Timestamps are the samples' simulation times (integer ns from the start of
the run), not their delivery times; a camera's latency is only reported in
``robotlab.json``. Each file is sorted by time; a reading at a time already
written is dropped and counted (``robotlab.json`` ``duplicates``). The
images keep every effect the run applied (noise, distortion, blur, rolling
shutter), and the calibration is the exact simulated one.

Refused with ValueError, leaving no output: a log that is not a replay
log, has no camera or IMU, or recorded no camera images (``record_bus``
``light``); a lens that is not pinhole, or a nonzero k3 (EuRoC's
radial-tangential model has k1, k2, p1, p2 only); an IMU away from the body
origin (the recorded velocity is the body origin's); an existing output.
The sequence is built in ``<output>.partial`` and renamed when complete.
"""

from collections.abc import Iterable, Mapping
import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ...core.algorithms import AlgorithmContext, SensorDescription, extrinsics
from ...core.camera import CameraCalibration
from ...core.serialization import decode
from ...simulation.gazebo.textures import write_png
from .replay import read_log
from .replay_log import recorded_context

FORMAT = "robotlab-euroc"
VERSION = 1
IMU_HEADER = (
    "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
    "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]"
)
CAMERA_HEADER = "#timestamp [ns],filename"
TRUTH_HEADER = (
    "#timestamp [ns], p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], "
    "q_RS_x [], q_RS_y [], q_RS_z [], v_RS_R_x [m s^-1], v_RS_R_y [m s^-1], "
    "v_RS_R_z [m s^-1], b_w_RS_S_x [rad s^-1], b_w_RS_S_y [rad s^-1], "
    "b_w_RS_S_z [rad s^-1], b_a_RS_S_x [m s^-2], b_a_RS_S_y [m s^-2], "
    "b_a_RS_S_z [m s^-2]"
)


class _Sequence:
    """Rows of one sequence being written into ``mav`` (see module docs)."""

    def __init__(self, mav: Path, imu: SensorDescription) -> None:
        self.mav = mav
        self.imu_from_body = Rotation.from_quat(imu.mount_quaternion_xyzw)
        self.rows: dict[str, dict[int, list[Any]]] = dict(
            cam0={}, imu0={}, state_groundtruth_estimate0={}
        )
        self.duplicates = dict.fromkeys(self.rows, 0)
        for folder in ("cam0/data", "imu0", "state_groundtruth_estimate0"):
            (mav / folder).mkdir(parents=True)

    def _add(self, stream: str, t_ns: int, row: list[Any]) -> bool:
        """Keep ``row`` unless ``stream`` already has one at ``t_ns``."""
        if t_ns in self.rows[stream]:
            self.duplicates[stream] += 1
            return False
        self.rows[stream][t_ns] = row
        return True

    def on_event(self, event: Mapping[str, Any]) -> None:
        """Take one ``replay.jsonl`` event; other sensors are ignored."""
        if event.get("event") == "truth":
            self._truth(event)
        elif event.get("kind") == "camera":
            sample = decode(event["sample"])
            name = f"{sample.sim_time_ns}.png"
            if self._add("cam0", sample.sim_time_ns, [name]):
                write_png(self.mav / "cam0" / "data" / name, sample.payload.image)
        elif event.get("kind") == "imu":
            sample = decode(event["sample"])
            reading = sample.payload
            row = [*reading.angular_rate_rad_s, *reading.specific_force_mps2]
            self._add("imu0", sample.sim_time_ns, row)

    def _truth(self, event: Mapping[str, Any]) -> None:
        """T_world_imu = T_world_body · T_body_imu (zero lever arm, checked)."""
        world_from_body = Rotation.from_quat(event["quaternion_xyzw"])
        x, y, z, w = (world_from_body * self.imu_from_body).as_quat()
        row = [
            *event["position_m"],
            w,
            x,
            y,
            z,
            *event["velocity_mps"],
            *event["gyro_bias_rad_s"],
            *event["accel_bias_mps2"],
        ]
        self._add("state_groundtruth_estimate0", int(event["sim_time_ns"]), row)

    def write_tables(self) -> dict[str, int]:
        """Write the three ``data.csv`` files sorted by time; row counts."""
        headers = dict(
            cam0=CAMERA_HEADER,
            imu0=IMU_HEADER,
            state_groundtruth_estimate0=TRUTH_HEADER,
        )
        for stream, rows in self.rows.items():
            lines = [headers[stream]]
            lines += [",".join(map(_cell, [t, *rows[t]])) for t in sorted(rows)]
            (self.mav / stream / "data.csv").write_text("\n".join(lines) + "\n")
        return {stream: len(rows) for stream, rows in self.rows.items()}


def export_euroc(log: Path, output: Path) -> dict[str, Any]:
    """Write the EuRoC sequence of the replay log ``log`` into the new
    directory ``output`` (see module docs); return ``robotlab.json``."""
    output = Path(output)
    if output.exists():
        raise ValueError(f"{output} already exists; choose a new directory")
    header, events = read_log(Path(log))
    context = recorded_context(header)
    camera, imu = _checked_sensors(context)
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        raise ValueError(f"{partial} exists (an earlier export failed); remove it")
    try:
        sequence = _Sequence(partial / "mav0", imu)
        for event in events:
            sequence.on_event(event)
        counts = sequence.write_tables()
        if counts["cam0"] == 0:
            raise ValueError(
                f"{log} has no camera images: record the run with "
                'algorithms.record_bus "all" and --render-sensors'
            )
        _write_sensor_files(partial / "mav0", header["settings"], camera, imu)
        report = _report(Path(log), header["settings"], counts, sequence.duplicates)
        (partial / "mav0" / "robotlab.json").write_text(json.dumps(report, indent=2))
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    partial.rename(output)
    return report


def _checked_sensors(
    context: AlgorithmContext,
) -> tuple[SensorDescription, SensorDescription]:
    """The camera and IMU descriptions; ValueError for what EuRoC cannot
    hold (module docs)."""
    missing = {"camera", "imu"} - set(context.sensors)
    if missing:
        raise ValueError(f"the run has no {' or '.join(sorted(missing))} sensor")
    camera, imu = context.sensors["camera"], context.sensors["imu"]
    calibration = camera.camera
    if calibration is None or calibration.lens_type != "pinhole":
        raise ValueError("EuRoC export needs a pinhole camera lens")
    if calibration.k3 != 0.0:
        raise ValueError("EuRoC's radial-tangential lens has no k3; set lens.k3 to 0")
    if any(v != 0.0 for v in imu.mount_position_m):
        raise ValueError(
            "EuRoC export needs the IMU at the body origin (sensors.imu.mount "
            "position_m [0, 0, 0]): the recorded velocity is the body origin's"
        )
    return camera, imu


def _write_sensor_files(
    mav: Path,
    settings: Mapping[str, Any],
    camera: SensorDescription,
    imu: SensorDescription,
) -> None:
    """cam0 and imu0 ``sensor.yaml`` (see module docs)."""
    rotation, offset = extrinsics(camera, imu, source_optical=True)
    body_from_camera = np.eye(4)
    body_from_camera[:3, :3], body_from_camera[:3, 3] = rotation, offset
    calibration = camera.camera
    assert calibration is not None  # checked in _checked_sensors
    (mav / "cam0" / "sensor.yaml").write_text(
        _yaml(_camera_yaml(calibration, camera.rate_hz, body_from_camera))
    )
    (mav / "imu0" / "sensor.yaml").write_text(
        _yaml(_imu_yaml(settings["sensors"]["imu"], imu.rate_hz))
    )


def _camera_yaml(
    calibration: CameraCalibration,
    rate_hz: float | None,
    body_from_camera: NDArray[np.float64],
) -> dict[str, Any]:
    return dict(
        sensor_type="camera",
        comment="RobotLab simulated camera, exact calibration",
        T_BS=dict(cols=4, rows=4, data=body_from_camera.flatten().tolist()),
        rate_hz=rate_hz,
        resolution=[calibration.width_px, calibration.height_px],
        camera_model="pinhole",
        intrinsics=[
            calibration.fx_px,
            calibration.fy_px,
            calibration.cx_px,
            calibration.cy_px,
        ],
        distortion_model="radial-tangential",
        distortion_coefficients=[
            calibration.k1,
            calibration.k2,
            calibration.p1,
            calibration.p2,
        ],
    )


def _imu_yaml(imu: Mapping[str, Any], rate_hz: float | None) -> dict[str, Any]:
    """imu0 ``sensor.yaml``: noise densities and random walks of the error
    model (largest axis; zero when it is off). Other IMU effects (vibration,
    imperfections, temperature) have no EuRoC field."""
    errors = imu["error_model"]

    def largest(key: str) -> float:
        return float(max(errors[key])) if errors["enabled"] else 0.0

    return dict(
        sensor_type="imu",
        comment="RobotLab simulated IMU; noise values from sensors.imu.error_model",
        T_BS=dict(cols=4, rows=4, data=np.eye(4).flatten().tolist()),
        rate_hz=rate_hz,
        gyroscope_noise_density=largest("gyro_noise_density_rad_s_per_sqrt_hz"),
        gyroscope_random_walk=largest("gyro_bias_random_walk_rad_s_per_sqrt_s"),
        accelerometer_noise_density=largest("accel_noise_density_mps2_per_sqrt_hz"),
        accelerometer_random_walk=largest("accel_bias_random_walk_mps2_per_sqrt_s"),
    )


def _report(
    log: Path,
    settings: Mapping[str, Any],
    counts: Mapping[str, int],
    duplicates: Mapping[str, int],
) -> dict[str, Any]:
    """``robotlab.json``: provenance and what EuRoC has no field for."""
    camera = settings["sensors"]["camera"]
    return dict(
        format=FORMAT,
        version=VERSION,
        source=str(log.resolve()),
        timestamps="simulation time in ns from the start of the run",
        rows=dict(counts),
        duplicates=dict(duplicates),
        camera=dict(
            latency_s=camera["latency_s"],
            exposure_time_s=camera["exposure_time_s"],
            rolling_shutter_readout_s=camera["rolling_shutter_readout_s"],
            intensity_noise=camera["intensity"],
            image_encoding="RGB PNG",
        ),
        imu=dict(
            readings="raw (sensors.imu error model, vibration, imperfections)",
            error_model=settings["sensors"]["imu"]["error_model"],
        ),
    )


def _cell(value: Any) -> str:
    """CSV text: integers as they are, floats with full precision."""
    return str(value) if isinstance(value, (int, str)) else repr(float(value))


def _yaml(fields: Mapping[str, Any]) -> str:
    """Flat EuRoC-style YAML (nested mappings one level deep); values are
    JSON, which YAML reads as flow scalars and lists."""
    # No "%YAML:1.0" line: EuRoC's own files have none, and PyYAML refuses it.
    lines = ["# Written by robotlab-export-euroc"]
    for key, value in fields.items():
        if isinstance(value, Mapping):
            lines.append(f"{key}:")
            lines += [f"  {k}: {json.dumps(v)}" for k, v in value.items()]
        else:
            lines.append(f"{key}: {json.dumps(value)}")
    return "\n".join(lines) + "\n"


def summary_lines(report: Mapping[str, Any]) -> Iterable[str]:
    """Short human-readable lines for the command line."""
    rows = report["rows"]
    yield (
        f"cam0 {rows['cam0']} images, imu0 {rows['imu0']} readings, "
        f"ground truth {rows['state_groundtruth_estimate0']} states"
    )
    dropped = {k: v for k, v in report["duplicates"].items() if v}
    if dropped:
        yield f"dropped readings at repeated times: {dropped}"
