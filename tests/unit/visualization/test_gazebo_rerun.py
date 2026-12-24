"""The Rerun recorder and its views, tested without Rerun."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robotlab.visualization.estimate_view import EstimateView
from robotlab.visualization.gazebo_rerun import GazeboRerunRecorder
from robotlab.visualization.message_view import MessageView
from robotlab.visualization.null_recorder import NullRecorder
from robotlab.visualization.path_view import PathView, display_path
from robotlab.visualization.rerun_stream import RerunStream, ScalarBatch
from robotlab.visualization.scene_view import SceneView


def test_display_paths_bound_long_run_work_and_preserve_endpoints():
    for size in (0, 1, 1999, 2000, 2001, 8301, 100000):
        positions = list(range(size))
        displayed = display_path(positions)
        assert len(displayed) <= 2000
        if size:
            assert displayed[0] == 0
            assert displayed[-1] == size - 1
            assert displayed == sorted(set(displayed))
        if size <= 2000:
            assert displayed == positions
        assert len(positions) == size


class FakeRerun:
    """Records logs, times, and graph columns. Shapes become dicts."""

    ViewCoordinates = SimpleNamespace(RIGHT_HAND_Z_UP="z up")

    def __init__(self) -> None:
        self.times: list[tuple[str, float]] = []
        self.logged: list[tuple[str, Any, bool]] = []
        self.columns: list[tuple[str, list[float], list[float]]] = []
        self.Scalars = SimpleNamespace(columns=lambda scalars: scalars)

    def __getattr__(self, shape: str) -> Any:
        if not shape[0].isupper():
            raise AttributeError(shape)
        return lambda *args, **fields: dict(shape=shape, args=args, **fields)

    def set_time(self, timeline, *, duration):
        self.times.append((timeline, duration))

    def log(self, path, shape, static=False):
        self.logged.append((path, shape, static))

    def TimeColumn(self, timeline, duration):
        return duration

    def send_columns(self, path, indexes, columns):
        self.columns.append((path, indexes[0], columns))

    def paths(self) -> list[str]:
        return [path for path, _, _ in self.logged]


def fake_stream() -> tuple[RerunStream, FakeRerun]:
    """A stream that sends graphs only when flushed by the test."""
    rerun = FakeRerun()
    return RerunStream(rerun, batch_period_sim_s=1e9), rerun


def recorder_with_columns():
    """Recorder without a scene; graph columns land in ``rerun.columns``."""
    recorder = GazeboRerunRecorder.__new__(GazeboRerunRecorder)
    recorder.stream, rerun = fake_stream()
    return recorder, rerun


def test_published_thrust_timeseries_and_zero_on_expiry():
    recorder, rerun = recorder_with_columns()
    event = dict(status="published", sim_time_ns=2_000_000_000, thrust_n=[1, 2, 3, 4])
    recorder.log_actuator_event(event)
    assert rerun.times == [("sim_time", 2)]
    recorder.log_actuator_event(dict(status="superseded", sim_time_ns=2, thrust_n=None))
    recorder.log_actuator_event(
        dict(status="expired", sim_time_ns=3_000_000_000, thrust_n=[0] * 4)
    )
    recorder.stream.flush()
    assert rerun.columns == [
        (f"actuators/thrust_target_n/rotor_{i}", [2.0, 3.0], [float(value), 0.0])
        for i, value in enumerate([1, 2, 3, 4])
    ]


def test_scalars_use_the_latest_set_time():
    recorder, rerun = recorder_with_columns()
    recorder.stream.set_time(1.5)
    recorder.log_vector("algorithms/x", [1, 2], labels=("a", "b"))
    recorder.stream.flush()
    assert rerun.columns == [
        ("algorithms/x/a", [1.5], [1.0]),
        ("algorithms/x/b", [1.5], [2.0]),
    ]


def test_path_is_redrawn_now_and_then_and_ends_at_the_last_position():
    stream, rerun = fake_stream()
    path = PathView(stream, "world/path", [1, 2, 3])
    for k in range(98):  # 100 Hz: 0.00 .. 0.97 s
        stream.set_time(k / 100)
        path.add(np.array([k, 0.0, 0.0]))
    assert len(rerun.logged) == 4  # every 0.2 s
    path.draw()
    path.draw()  # nothing new: not drawn again
    assert len(rerun.logged) == 5 and len(path.positions) == 98
    [line] = rerun.logged[-1][1]["args"][0]
    assert line[0][0] == 0 and line[-1][0] == 97


def estimate(time_ns: int, position=None, quaternion=None, velocity=None) -> Any:
    payload = SimpleNamespace(
        position_m=position, quaternion_xyzw=quaternion, velocity_mps=velocity
    )
    return SimpleNamespace(sim_time_ns=time_ns, payload=payload)


def test_estimate_graphs_keep_every_sample_while_the_body_moves_at_50_hz():
    stream, rerun = fake_stream()
    view = EstimateView(stream)
    for k in range(200):  # 200 Hz for 1 s
        time_ns = k * 5_000_000
        view.add_truth(time_ns, np.zeros(3))
        view.log(estimate(time_ns, position=np.array([3.0, 4.0, 0.0])))
    assert rerun.paths().count("world/ekf") == 50
    assert [static for path, _, static in rerun.logged if path.endswith("body")] == [
        True
    ]
    stream.flush()
    graphs = {path: values for path, _, values in rerun.columns}
    assert graphs["estimation/position_error_m"] == [5.0] * 200
    assert graphs["estimation/position/y"] == [4.0] * 200


def test_attitude_only_estimate_is_drawn_at_the_true_position():
    stream, rerun = fake_stream()
    view = EstimateView(stream)
    view.log(estimate(0, quaternion=np.array([0, 0, 1, 0])))
    assert rerun.logged == []  # no truth yet: nowhere to draw it
    view.add_truth(1000, np.array([1.0, 2.0, 3.0]))
    view.log(estimate(1000, quaternion=np.array([0, 0, 1, 0])))
    pose = rerun.logged[-1][1]
    assert pose["translation"].tolist() == [1, 2, 3]
    assert pose["quaternion"].tolist() == [0, 0, 1, 0]


WORLD = """<sdf><world>
<model name="drone"><link name="base_link">
  <sensor name="lidar"><pose>0 0 0.3 0 0 0</pose></sensor>
  <sensor name="contact"/></link></model>
<model name="ground"/><model name="surfaces"/>
<model name="wall"><pose>5 0 1 0 0 0</pose>
  <link><visual><geometry><box><size>1 2 3</size></box></geometry></visual></link>
</model></world></sdf>"""


@pytest.fixture
def scene(tmp_path: Path) -> tuple[SceneView, FakeRerun]:
    world = tmp_path / "world.sdf"
    world.write_text(WORLD)
    stream, rerun = fake_stream()
    view = SceneView(stream, world, "drone")
    view.draw(
        body_size_m=(0.4, 0.4, 0.1),
        body_color=[1, 2, 3],
        target_m=None,
        optical_flow_mount=None,
    )
    return view, rerun


def pose(name: str, x: float) -> Any:
    return SimpleNamespace(
        name=name,
        position=SimpleNamespace(x=x, y=0.0, z=0.0),
        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
    )


def test_scene_shows_sensors_and_obstacles_from_the_world_file(scene):
    view, rerun = scene
    assert view.obstacle_names == {"wall"}
    assert view.lidar_pose == [0, 0, 0.3, 0, 0, 0] and view.tether_anchor is None
    shapes = {path: shape for path, shape, _ in rerun.logged}
    assert shapes["world/obstacles/wall/box0"]["half_sizes"][0].tolist() == [
        0.5,
        1,
        1.5,
    ]
    assert "world/drone/sensors/lidar/marker" in shapes
    assert not any("contact" in path or "surfaces" in path for path in shapes)


def test_obstacle_is_logged_only_when_it_moves(scene):
    view, rerun = scene
    rerun.logged.clear()
    for x in (1.0, 1.0, 2.0):
        view.move_obstacle(pose("wall", x))
    assert rerun.paths() == ["world/obstacles/wall"] * 2
    view.add_obstacle("ball", (1, 1, 1))
    view.remove_obstacle("ball")
    assert view.obstacle_names == {"wall"}


def test_messages_are_counted_and_unknown_kinds_ignored(scene, tmp_path):
    view, rerun = scene
    stream = RerunStream(rerun, batch_period_sim_s=1e9)
    messages = MessageView(
        stream,
        view,
        EstimateView(stream),
        vehicle="drone",
        body_color=[1, 2, 3],
        target_m=(3, 4, 0),
        output=tmp_path,
    )
    odometry = SimpleNamespace(pose=pose("drone", 0.0))
    messages.log("odometry", odometry, 0.5)
    messages.log("airspeed", object(), 0.5)
    assert messages.counts == {"odometry": 1, "airspeed": 1}
    stream.flush()
    assert rerun.columns == [("tracking/error_m", [0.5], [5.0])]


def test_null_recorder_ignores_recorder_calls_only():
    recorder = NullRecorder()
    recorder.log("imu", object(), 0.0)
    recorder.log_wheels(0.0, None, None)
    recorder.add_obstacle("x", (1, 1, 1))
    recorder.close()
    with pytest.raises(AttributeError, match="lgo_vector"):
        recorder.lgo_vector("x", [1])


def test_scalar_batch_keeps_every_sample_and_flushes_by_sim_time():
    sent = []
    batch = ScalarBatch(lambda *column: sent.append(column), period_sim_s=0.1)
    for k in range(10):  # 0.00 .. 0.09 s: one batch still open
        batch.add("a", k * 0.01, k)
    assert sent == []
    batch.add("a", 0.1, 10)  # period reached: everything so far is sent
    batch.add("b", 0.11, -1)
    assert sent == [("a", [k * 0.01 for k in range(10)] + [0.1], list(range(11)))]
    batch.flush()
    assert sent[1:] == [("b", [0.11], [-1.0])]
    batch.flush()  # nothing buffered: nothing sent
    assert len(sent) == 2


def test_scalar_batch_rejects_negative_period():
    with pytest.raises(ValueError):
        ScalarBatch(lambda *column: None, period_sim_s=-1)
