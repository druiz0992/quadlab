"""Reading runs for ``robotlab-plot``, and the picture itself."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robotlab.core.track import Track
from robotlab.experiments.harness.flight_curves import (
    TimeRange,
    load_curves,
    plot_runs,
    run_names,
)
from robotlab.visualization.flight_plots import (
    ERROR,
    ESTIMATE,
    LINE,
    SPEED,
    STEER,
    THRUST,
    TILT,
    draw_flights,
)

TILTED_30_DEG = [np.sin(np.pi / 12), 0.0, 0.0, np.cos(np.pi / 12)]


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _flight(run: Path, offset_m: float = 0.3) -> Path:
    """2 s along x at 1 m/s, ``offset_m`` beside the wanted path."""
    run.mkdir(parents=True)
    times = [round(k * 0.1, 3) for k in range(21)]
    _write(
        run / "telemetry.jsonl",
        [
            dict(time=t, position=[t, offset_m, 1.0], quaternion=TILTED_30_DEG)
            for t in times
        ],
    )
    # No command at first, as during start-up.
    _write(
        run / "commands.jsonl",
        [
            dict(time=t, target=[t, 0.0, 1.0], thrust_n=[3.0, 4.0 + t, 3.0, 3.0])
            for t in times[5:]
        ],
    )
    rows = [
        dict(sim_time_ns=round(t * 1e9), position_m=[t, offset_m, 1.1]) for t in times
    ]
    _write(run / "estimates.jsonl", [dict(sim_time_ns=0, position_m=None), *rows])
    (run / "drone-resolved.json").write_text(
        json.dumps({"derived": {"max_rotor_thrust_n": 8.5}})
    )
    return run


def test_curves_of_a_flight(tmp_path: Path) -> None:
    flight = load_curves(_flight(tmp_path / "a"), "a", TimeRange())
    np.testing.assert_allclose(flight.over_time[ERROR].values, 0.3)
    assert flight.over_time[ERROR].time_s[0] == 0.5  # from the first command
    np.testing.assert_allclose(flight.over_time[TILT].values, 30)
    np.testing.assert_allclose(flight.over_time[THRUST].values[[0, -1]], [4.5, 6.0])
    np.testing.assert_allclose(flight.over_time[ESTIMATE].values, 0.1)
    assert flight.max_rotor_thrust_n == 8.5


def test_time_range_cuts_every_curve(tmp_path: Path) -> None:
    run = _flight(tmp_path / "a")
    flight = load_curves(run, "a", TimeRange(1.0, 1.5))
    np.testing.assert_allclose(flight.path_m[[0, -1], 0], [1.0, 1.5])
    for curve in flight.over_time.values():
        assert (curve.time_s[0], curve.time_s[-1]) == (1.0, 1.5)
    with pytest.raises(ValueError, match="nothing in the chosen time range"):
        load_curves(run, "a", TimeRange(50, 60))
    with pytest.raises(ValueError, match="before the end"):
        TimeRange(3, 2)


def test_a_car_shows_line_speed_and_steering(tmp_path: Path) -> None:
    run = _flight(tmp_path / "car")
    (run / "estimates.jsonl").unlink()
    commands = [dict(time=t, steer_angle_rad=[-0.1, 0.0]) for t in (0.0, 1.0)]
    _write(run / "commands.jsonl", commands)
    track = Track.from_route([[-1, 0], [5, 0]], 4.0)
    (run / "track.json").write_text(json.dumps(track.to_json()))
    flight = load_curves(run, "car", TimeRange())
    assert set(flight.over_time) == {LINE, SPEED, STEER, TILT}
    np.testing.assert_allclose(flight.over_time[LINE].values, 0.3)
    np.testing.assert_allclose(flight.over_time[SPEED].values, 1.0)
    np.testing.assert_allclose(flight.over_time[STEER].values, np.degrees(-0.1))
    assert flight.wanted_path_m is not None
    np.testing.assert_array_equal(flight.wanted_path_m, track.points)
    assert len(draw_flights([flight]).subfigs[1].axes) == 4


def test_a_skid_steered_robot_without_a_track(tmp_path: Path) -> None:
    run = _flight(tmp_path / "rover")
    (run / "estimates.jsonl").unlink()
    _write(run / "commands.jsonl", [dict(time=0.0, steer_angle_rad=[0.0, 0.0])])
    flight = load_curves(run, "rover", TimeRange())
    assert set(flight.over_time) == {SPEED, TILT} and flight.wanted_path_m is None


def test_a_biped_run_can_be_read(tmp_path: Path) -> None:
    rows = [
        dict(
            sim_time_ns=k * 20_000_000,
            position_m=[0.1 * k, 0, 0.2],
            quaternion_xyzw=TILTED_30_DEG,
        )
        for k in range(5)
    ]
    _write(tmp_path / "telemetry.jsonl", rows)
    _write(tmp_path / "commands.jsonl", [dict(sim_time_ns=0, joint_target_rad=[0.0])])
    flight = load_curves(tmp_path, "biped", TimeRange())
    np.testing.assert_allclose(flight.path_m[-1], [0.4, 0])
    np.testing.assert_allclose(flight.over_time[TILT].time_s[-1], 0.08)


def test_picture_and_table_of_two_runs(tmp_path: Path) -> None:
    runs = [_flight(tmp_path / "a"), _flight(tmp_path / "b", 0.6)]
    output = tmp_path / "new" / "compare.png"
    text = plot_runs(runs, output, TimeRange())
    assert output.read_bytes().startswith(b"\x89PNG")
    errors = [line.split()[-2:] for line in text.splitlines()[1:3]]
    assert errors == [["0.300", "0.300"], ["0.600", "0.600"]]
    flights = [load_curves(r, r.name, TimeRange()) for r in runs]
    figure = draw_flights(flights)
    assert [t.get_text() for t in figure.legends[0].get_texts()] == ["wanted", "a", "b"]
    assert len(figure.subfigs[1].axes) == 4
    with pytest.raises(ValueError, match="1 to 3 runs"):
        draw_flights(flights * 2)


def test_names_are_short_but_different(tmp_path: Path) -> None:
    assert run_names([tmp_path / "x/run", tmp_path / "y/run"]) == ["x/run", "y/run"]
    assert run_names([tmp_path / "x", tmp_path / "y"]) == ["x", "y"]
    with pytest.raises(ValueError, match="twice"):
        run_names([tmp_path / "x", tmp_path / "x"])


def test_a_folder_without_a_flight_is_explained(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no telemetry.jsonl"):
        load_curves(tmp_path, "x", TimeRange())
