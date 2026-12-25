"""EuRoC export of a replay log (no Gazebo; synthetic recording)."""

from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np
import pytest

from robotlab.core.algorithms import AlgorithmContext, SensorDescription
from robotlab.core.camera import CameraCalibration
from robotlab.core.measurements import CameraFrame, GpsReading, ImuReading, Sample
from robotlab.core.vehicle import DroneProperties
from robotlab.experiments.harness.euroc_export import export_euroc
from robotlab.experiments.harness.replay_log import ReplayRecorder
from robotlab.simulation.gazebo.config import load_drone_config

CALIBRATION = CameraCalibration(4, 3, 200.0, 201.0, 1.5, 1.0, k1=-0.1, p2=0.01)
# Yawed 90 deg about z: sensor x is body y.
YAWED = (0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5))


def sensors(
    *, camera: CameraCalibration = CALIBRATION, imu_position=(0.0, 0.0, 0.0)
) -> dict[str, SensorDescription]:
    return {
        "imu": SensorDescription("imu", "drone/imu", 200.0, imu_position, YAWED),
        "camera": SensorDescription(
            "camera", "drone/camera", 10.0, (0.3, 0.0, 0.1), camera=camera
        ),
    }


def record(
    path: Path,
    descriptions: dict[str, SensorDescription] | None = None,
    mode: str = "all",
) -> Path:
    """A short log: two camera frames (one repeated), IMU readings out of
    order, two truth states."""
    context = AlgorithmContext(
        GpsReading(40.0, -3.7, 650.0),
        DroneProperties(),
        descriptions or sensors(),
    )
    settings = load_drone_config().data
    log = path / "replay.jsonl"
    recorder = ReplayRecorder(log, mode, settings, context, 9.81)
    image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    for sequence, t_ns in enumerate((100_000_000, 200_000_000, 200_000_000), 1):
        frame = CameraFrame(image)
        recorder.on_sample(
            t_ns, "camera", Sample("c", sequence, 0, t_ns, 0, "drone/camera", frame)
        )
    for sequence, t_ns in enumerate((10_000_000, 5_000_000), 1):
        reading = ImuReading(np.array([0.1, 0.2, 9.8]), np.array([1e-3, 2e-3, 3e-3]))
        recorder.on_sample(
            t_ns, "imu", Sample("i", sequence, 0, t_ns, 0, "drone/imu", reading)
        )
    for t_ns in (0, 20_000_000):
        recorder.on_truth(
            t_ns,
            [1.0, 2.0, 3.0],
            [0.5, 0.0, 0.0],
            [0, 0, 0, 1],
            ([0, 0, 0.1], [0.01, 0, 0]),
        )
    recorder.close()
    return log


def rows(path: Path) -> list[list[str]]:
    lines = path.read_text().splitlines()
    assert lines[0].startswith("#timestamp")
    return [line.split(",") for line in lines[1:]]


def png_pixels(path: Path) -> np.ndarray:
    """Decode the exporter's 8-bit RGB PNG (one IDAT, filter 0 per row)."""
    data = path.read_bytes()
    width, height = struct.unpack(">II", data[16:24])
    start = data.index(b"IDAT") + 4
    length = struct.unpack(">I", data[start - 8 : start - 4])[0]
    raw = zlib.decompress(data[start : start + length])
    rows = [
        raw[r * (3 * width + 1) + 1 : (r + 1) * (3 * width + 1)] for r in range(height)
    ]
    return np.frombuffer(b"".join(rows), np.uint8).reshape(height, width, 3)


def test_export_writes_a_euroc_sequence(tmp_path: Path) -> None:
    report = export_euroc(record(tmp_path), tmp_path / "seq")
    mav = tmp_path / "seq" / "mav0"
    assert not (tmp_path / "seq.partial").exists()
    assert rows(mav / "cam0" / "data.csv") == [
        ["100000000", "100000000.png"],
        ["200000000", "200000000.png"],
    ]
    np.testing.assert_array_equal(
        png_pixels(mav / "cam0" / "data" / "100000000.png"),
        np.arange(36, dtype=np.uint8).reshape(3, 4, 3),
    )
    imu = rows(mav / "imu0" / "data.csv")
    assert [r[0] for r in imu] == ["5000000", "10000000"]  # sorted
    assert [float(v) for v in imu[0][1:]] == [1e-3, 2e-3, 3e-3, 0.1, 0.2, 9.8]
    truth = [
        [float(v) for v in r]
        for r in rows(mav / "state_groundtruth_estimate0" / "data.csv")
    ]
    # Level body, IMU yawed 90 deg: q_world_imu is that yaw (w, x, y, z).
    np.testing.assert_allclose(
        truth[1][1:8], [1, 2, 3, np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    )
    np.testing.assert_allclose(truth[1][8:], [0.5, 0, 0, 0.01, 0, 0, 0, 0, 0.1])
    assert report["duplicates"] == dict(cam0=1, imu0=0, state_groundtruth_estimate0=0)
    assert report["rows"]["cam0"] == 2 and report["camera"]["latency_s"] == 0.0


def test_camera_sensor_yaml_has_the_imu_frame_extrinsics(tmp_path: Path) -> None:
    # PyYAML is how EuRoC readers (FusionLab) load it; not a RobotLab dependency.
    yaml = pytest.importorskip("yaml")
    export_euroc(record(tmp_path), tmp_path / "seq")
    camera = yaml.safe_load((tmp_path / "seq/mav0/cam0/sensor.yaml").read_text())
    assert camera["intrinsics"] == [200.0, 201.0, 1.5, 1.0]
    assert camera["distortion_coefficients"] == [-0.1, 0.0, 0.0, 0.01]
    assert camera["resolution"] == [4, 3] and camera["rate_hz"] == 10.0
    t_bs = np.array(camera["T_BS"]["data"]).reshape(4, 4)
    # Optical z (forward) is body x, which is IMU -y for an IMU yawed 90 deg;
    # the camera's 0.3 m forward offset is IMU -0.3 m along y.
    np.testing.assert_allclose(t_bs[:3, 2], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(t_bs[:3, 3], [0, -0.3, 0.1], atol=1e-12)
    imu = yaml.safe_load((tmp_path / "seq/mav0/imu0/sensor.yaml").read_text())
    assert imu["sensor_type"] == "imu" and imu["gyroscope_noise_density"] == 0.0


def test_export_refuses_what_euroc_cannot_hold(tmp_path: Path) -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        (dict(camera=CameraCalibration(4, 3, 1, 1, 1, 1, k3=0.1)), "no k3"),
        (dict(camera=CameraCalibration(4, 3, 1, 1, 1, 1, "equidistant")), "pinhole"),
        (dict(imu_position=(0.1, 0.0, 0.0)), "IMU at the body origin"),
    ]
    for index, (options, message) in enumerate(cases):
        folder = tmp_path / str(index)
        folder.mkdir()
        log = record(folder, sensors(**options))
        with pytest.raises(ValueError, match=message):
            export_euroc(log, folder / "seq")
        assert not (folder / "seq").exists()
    light = tmp_path / "light"
    light.mkdir()
    with pytest.raises(ValueError, match="no camera images"):
        export_euroc(record(light, mode="light"), light / "seq")
    assert not (light / "seq").exists() and not (light / "seq.partial").exists()
    with pytest.raises(ValueError, match="already exists"):
        export_euroc(record(tmp_path / "0"), tmp_path / "0")
