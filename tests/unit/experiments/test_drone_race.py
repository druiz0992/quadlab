"""Drone race: gates, racing line, referee, opponents, world, and settings."""

import json
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from robotlab.core.gates import Gate, GateCourse
from robotlab.evaluation.gate_race import GateRace
from robotlab.evaluation.health import HealthThresholds, RunHealth
from robotlab.experiments.multirotor.race import (
    PLAYER,
    DroneRace,
    RaceOpponent,
    dodge,
    result_table,
)
from robotlab.simulation.gazebo.config import load_drone_config
from robotlab.simulation.gazebo.world import build_world, load_scene
from robotlab.simulation.racing_line import RacingLine

SCENE = "worlds/drone_race.json"
SCENARIO = "configs/scenarios/drone_race.json"
GATE = Gate((10.0, 0.0, 2.0), 0.0, 4.0, 3.0)


@pytest.fixture(scope="module")
def course() -> GateCourse:
    course = GateCourse.from_scene(load_scene(SCENE))
    assert course is not None
    return course


# Gates ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "before, after, inside",
    [
        ((9, 0, 2), (11, 0, 2), True),
        ((9, 1.9, 3.4), (11, 1.9, 3.4), True),
        ((9, 2.1, 2), (11, 2.1, 2), False),  # beside it
        ((9, 0, 4), (11, 0, 4), False),  # above it
        ((11, 0, 2), (9, 0, 2), None),  # wrong direction
        ((8, 0, 2), (9, 0, 2), None),  # not there yet
    ],
)
def test_gate_crossing(before, after, inside):
    crossing = GATE.crossing(before, after)
    assert (None if crossing is None else crossing.inside) == inside


def test_gate_direction_follows_its_yaw():
    gate = Gate((0.0, 5.0, 2.0), 90.0, 4.0, 3.0)
    crossing = gate.crossing((0, 4, 2), (0, 8, 2))
    assert crossing is not None and crossing.inside
    assert crossing.fraction == pytest.approx(0.25)


@pytest.mark.parametrize(
    "race, message",
    [
        ({}, "needs gates"),
        ({"gates": []}, "at least three"),
        ({"gates": [{"position_m": [0, 0, 2]}]}, "needs exactly"),
        (
            {
                "gates": [
                    dict(position_m=[0, 0, 1], yaw_deg=0, width_m=4, height_m=3),
                ]
            },
            "below the ground",
        ),
    ],
)
def test_invalid_courses_are_rejected(race, message):
    with pytest.raises(ValueError, match=message):
        GateCourse.from_scene({"race": race})


# Racing line ----------------------------------------------------------------


@pytest.mark.parametrize("offset", [0.0, 0.6, -0.6])
def test_line_flies_through_every_gate_in_order(course, offset):
    line = RacingLine(course.gates, 7.0, 6.0, offset)
    race = GateRace(course, 1, ["a"])
    race.start(0.0)
    for step in range(round((line.length_m + 10) / 0.5)):
        race.on_position("a", step * 0.1, line.at(step * 0.5).position_m)
    assert race.finished("a")
    assert race.summary()["ranking"][0]["missed_gates"] == 0


def test_line_slows_down_for_curves_and_brakes_in_time(course):
    line = RacingLine(course.gates, 12.0, 6.0)
    places = [line.at(s) for s in np.arange(0, line.length_m, 0.25)]
    speeds = np.array([p.speed_mps for p in places])
    assert speeds.max() == 12.0 and speeds.min() < 8.0
    braking = (speeds[:-1] ** 2 - speeds[1:] ** 2) / (2 * 0.25)
    assert braking.max() < 6.0 * 1.1


def test_nearest_place_keeps_counting_over_the_laps(course):
    line = RacingLine(course.gates, 7.0, 6.0)
    position = line.at(3.0).position_m
    around = line.length_m + 1.0
    assert line.nearest(position, around) == pytest.approx(line.length_m + 3, abs=0.5)


# Referee --------------------------------------------------------------------


def fly(race: GateRace, name: str, times, points) -> None:
    for time_s, point in zip(times, points):
        race.on_position(name, time_s, np.asarray(point, float))


def straight_course() -> GateCourse:
    gates = tuple(Gate((x, 0.0, 2.0), 0.0, 4.0, 3.0) for x in (10.0, 20.0, 30.0))
    return GateCourse(gates)


def test_lap_times_and_ranking():
    race = GateRace(straight_course(), 1, ["slow", "fast"])
    race.start(5.0)
    points = [(x, 0, 2) for x in (0, 15, 25, 35)]
    fly(race, "fast", (5, 6, 7, 8), points)
    fly(race, "slow", (5, 7, 9, 11), points)
    assert race.ranking() == ["fast", "slow"]
    first = race.summary()["ranking"][0]
    assert first["finished"] and first["total_time_s"] == pytest.approx(2.5)
    assert "1. fast: 2.50 s, best lap 2.50 s, 3 gates" in result_table(race.summary())


def test_a_missed_gate_must_be_flown_again():
    race = GateRace(straight_course(), 1, ["a"])
    race.start(0.0)
    fly(race, "a", (0, 1, 2), [(0, 0, 2), (5, 5, 2), (15, 5, 2)])
    assert race.next_gate("a") == 1
    assert race.summary()["ranking"][0]["missed_gates"] == 1
    # The second gate does not count before the first.
    fly(race, "a", (3, 4), [(15, 0, 2), (25, 0, 2)])
    assert race.next_gate("a") == 1
    fly(race, "a", (5, 6), [(5, 0, 2), (15, 0, 2)])
    assert race.next_gate("a") == 2


def test_gates_before_the_start_do_not_count():
    race = GateRace(straight_course(), 1, ["a"])
    fly(race, "a", (0, 1), [(0, 0, 2), (15, 0, 2)])
    assert race.next_gate("a") == 1 and not race.summary()["started"]


# Opponents ------------------------------------------------------------------


def odometry(position, time_s: float) -> Any:
    seconds = int(time_s)
    xyz = lambda v: SimpleNamespace(x=v[0], y=v[1], z=v[2])  # noqa: E731
    stamp = SimpleNamespace(sec=seconds, nsec=round((time_s - seconds) * 1e9))
    return SimpleNamespace(
        header=SimpleNamespace(stamp=stamp),
        pose=SimpleNamespace(
            position=xyz(position),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
        twist=SimpleNamespace(linear=xyz((0, 0, 0)), angular=xyz((0, 0, 0))),
    )


def test_opponents_wait_for_the_player_then_accelerate(course):
    sent: list[np.ndarray] = []
    line = RacingLine(course.gates, 7.0, 6.0)
    opponent = RaceOpponent("blue", line, 6.0, lambda v, w: sent.append(v))
    race = DroneRace(course, [opponent], laps=1, start_distance_m=0.5)
    start, still = np.array([0.0, 0.0, 1.0]), np.zeros(3)
    race.on_truth(0.0, start, still)
    race.on_truth(0.1, start - [0, 0, 0.8], still)  # sagging is not a start
    race.on_opponent("opponent:blue", odometry((0, 1.5, 1.5), 0.1))
    assert not race.started and np.allclose(sent[-1], 0)
    assert race.status() == "Fly forward to start the race"
    race.on_truth(0.2, start + [0.6, 0, 0], still)
    for step in range(20):
        race.on_opponent("opponent:blue", odometry((0, 0, 2.0), 0.2 + step * 0.02))
    assert race.started and 1.0 < np.linalg.norm(sent[-1]) < 7.5
    assert race.status() == "Lap 1/1, gate 1, place 1 of 2"
    assert [state.name for state in race.states()] == ["blue"]


def test_dodging_only_for_drones_just_ahead():
    here, ahead = np.zeros(3), np.array([1.0, 0.0, 0.0])
    still = np.zeros(3)
    limit, sideways = dodge(here, ahead, [(np.array([3.0, -0.4, 0.0]), still)])
    assert limit == 2.0 and sideways[1] > 0 and sideways[0] == pytest.approx(0)
    limit, sideways = dodge(here, ahead, [(np.array([3.0, 0.0, 0.0]), still)])
    assert np.linalg.norm(sideways) > 1  # exactly behind: still picks a side
    for free in ([-3.0, 0, 0], [9.0, 0, 0], [3.0, 2.0, 0]):
        limit, sideways = dodge(here, ahead, [(np.array(free), still)])
        assert limit == float("inf") and not sideways.any()


# World, settings, health ----------------------------------------------------


def test_world_has_gates_and_coloured_opponents(tmp_path):
    config = load_drone_config(SCENARIO)
    path = build_world(load_scene(SCENE), tmp_path / "world.sdf", config=config)
    root = ET.parse(path)
    names = [m.get("name") for m in root.findall("./world/model")]
    assert names.count("drone") == 1 and "race_gate_8" in names
    colours = {
        root.findtext(
            f"./world/model[@name='{name}']/link"
            "/visual[@name='body_visual']/material/diffuse"
        )
        for name in ("blue", "yellow", "purple")
    }
    assert None not in colours and len(colours) == 3


def opponent_entry(**changes: Any) -> dict[str, Any]:
    entry = dict(name="red", speed_mps=5, corner_accel_mps2=5, lateral_offset_m=0)
    return {**entry, "color": [1, 0, 0], **changes}


@pytest.mark.parametrize(
    "opponents, message",
    [
        ([opponent_entry(), opponent_entry()], "unique"),
        ([opponent_entry(name="you")], "already used"),
        ([opponent_entry(speed_mps=0)], "positive"),
        ([opponent_entry(color=[2, 0, 0])], "from 0 to 1"),
        ([{"name": "red"}], "needs exactly"),
    ],
)
def test_invalid_opponents_are_rejected(tmp_path, opponents, message):
    path = tmp_path / "layer.json"
    path.write_text(json.dumps({"race": {"opponents": opponents}}))
    with pytest.raises(ValueError, match=message):
        load_drone_config(str(path))


def test_opponents_need_gates_and_start_positions(tmp_path):
    config = load_drone_config(SCENARIO)
    with pytest.raises(ValueError, match="needs a scene with race gates"):
        build_world({"obstacles": []}, tmp_path / "a.sdf", config=config)
    scene = load_scene(SCENE)
    scene["race"]["grid_m"] = scene["race"]["grid_m"][:2]
    with pytest.raises(ValueError, match="2 start positions"):
        build_world(scene, tmp_path / "b.sdf", config=config)


def test_bumping_an_opponent_is_only_a_warning():
    settings = load_drone_config().data["health"]
    health = RunHealth(
        HealthThresholds.from_settings(settings), vehicles=frozenset({"blue"})
    )
    level = np.array([0.0, 0.0, 0.0, 1.0])
    for step in range(10):
        moving = np.array([8.0, 0.0, 0.0])
        health.on_truth(step * 10_000_000, np.array([0, 0, 2.0]), moving, level)
    health.on_contact(95_000_000, "drone::base_link::body", "blue::base_link::body")
    summary = health.summary(
        completed=True, exit_reason="duration", dropped={}, ordering_timeouts=0
    )
    assert summary["verdict"] == "warning"
    assert [f["kind"] for f in summary["findings"]] == ["vehicle_contact"]
