"""A drone race: the opponents, the referee, and the start.

The race starts when your drone moves away from its start position. Until
then the opponents wait, so you have time to click the keyboard window.

Opponents are moving targets. Each follows its ``RacingLine`` and gets a new
velocity at every position message; Gazebo moves it (gravity off) and handles
collisions. They dodge other drones that are in their way, but they don't
fight for a place. Your own drone keeps its full physics.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ...core.gates import GateCourse
from ...core.opponents import OpponentState
from ...evaluation.gate_race import GateRace
from ...simulation.gazebo.ingress import OPPONENT_KIND_PREFIX
from ...simulation.gazebo.messages import timestamp_ns, vector
from ...simulation.gazebo.odometry import OdometryVelocityFix
from ...simulation.gazebo.race_models import (
    OPPONENT_COMMAND_TOPIC,
    OPPONENT_ODOMETRY_TOPIC,
)
from ...simulation.racing_line import RacingLine

PLAYER = "you"
# How quickly an opponent returns to its line and to level after a knock (1/s).
LINE_GAIN_PER_S = 2.0
TURN_GAIN_PER_S = 5.0
MAX_CORRECTION_MPS = 4.0
# Dodging: an opponent looks this far ahead (m) for drones closer than
# DODGE_WIDTH_M to its path. It then moves sideways at DODGE_SPEED_MPS, which
# ends about 1 m beside its line, and is at most PASSING_SPEED_MPS faster.
LOOK_AHEAD_M = 5.0
DODGE_WIDTH_M = 1.0
DODGE_SPEED_MPS = 2.2
PASSING_SPEED_MPS = 2.0

# Position (m) and velocity (m/s) of another drone, world axes.
Other = tuple[NDArray[np.float64], NDArray[np.float64]]

# ``publish(linear, angular)``: velocity (m/s) and turn rate (rad/s), body axes.
Publish = Callable[[NDArray[np.float64], NDArray[np.float64]], None]


class RaceOpponent:
    """One opponent. ``state`` is its latest true state, None at first."""

    def __init__(
        self, name: str, line: RacingLine, accel: float, publish: Publish
    ) -> None:
        self.name = name
        self.state: OpponentState | None = None
        self._line, self._accel, self._publish = line, accel, publish
        self._fix = OdometryVelocityFix()
        self._home: NDArray[np.float64] | None = None
        self._distance_m: float | None = None
        self._speed_mps = 0.0
        self._last_ns: int | None = None

    def on_odometry(
        self, message: Any, racing: bool, others: Sequence[Other] = ()
    ) -> OpponentState:
        """Store the true state and send the next velocity."""
        stamp = timestamp_ns(message)
        position, q = vector(message.pose.position), message.pose.orientation
        quaternion = np.array([q.x, q.y, q.z, q.w])
        attitude = Rotation.from_quat(quaternion)
        velocity, rates = self._fix.correct(
            stamp,
            position,
            quaternion,
            attitude.apply(vector(message.twist.linear)),
            vector(message.twist.angular),
        )
        self.state = OpponentState(
            self.name, stamp, position, velocity, quaternion, rates
        )
        dt_s = 0.0 if self._last_ns is None else (stamp - self._last_ns) * 1e-9
        self._last_ns = stamp
        world, direction = self._guide(position, racing, others, dt_s)
        self._publish(attitude.inv().apply(world), _turn_rate(attitude, direction))
        return self.state

    def _guide(
        self,
        position: NDArray[np.float64],
        racing: bool,
        others: Sequence[Other],
        dt_s: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        """Velocity (world) and direction to face; None keeps the heading."""
        if self._home is None:
            self._home = position
        if not racing:
            return _limited(LINE_GAIN_PER_S * (self._home - position)), None
        self._distance_m = self._line.nearest(position, self._distance_m)
        place = self._line.at(self._distance_m)
        limit, sideways = dodge(position, place.direction, others)
        # Accelerate gently; the line already brakes in time for curves.
        self._speed_mps = min(
            place.speed_mps, limit, self._speed_mps + self._accel * dt_s
        )
        back = _limited(LINE_GAIN_PER_S * (place.position_m - position))
        return self._speed_mps * place.direction + back + sideways, place.direction


def dodge(
    position_m: NDArray[np.float64],
    direction: NDArray[np.float64],
    others: Sequence[Other],
) -> tuple[float, NDArray[np.float64]]:
    """Speed limit (m/s) and extra sideways velocity (m/s, world) to pass the
    drones just ahead; no limit and zero when the way is free."""
    limit, sideways = float("inf"), np.zeros(3)
    for other_position, other_velocity in others:
        gap = other_position - position_m
        ahead = float(gap @ direction)
        aside = position_m - other_position + ahead * direction
        distance = float(np.linalg.norm(aside))
        if not 0 < ahead < LOOK_AHEAD_M or distance > DODGE_WIDTH_M:
            continue
        if distance < 0.05:  # exactly behind: pass on the left
            aside, distance = np.array([-direction[1], direction[0], 0.0]), 1.0
        sideways = DODGE_SPEED_MPS * aside / distance
        limit = min(
            limit, max(0.0, float(other_velocity @ direction)) + PASSING_SPEED_MPS
        )
    return limit, sideways


def _limited(velocity: NDArray[np.float64]) -> NDArray[np.float64]:
    speed = float(np.linalg.norm(velocity))
    return velocity * min(1.0, MAX_CORRECTION_MPS / max(speed, 1e-9))


def _turn_rate(
    attitude: Rotation, direction: NDArray[np.float64] | None
) -> NDArray[np.float64]:
    """Turn rate (rad/s, body axes) towards level flight along ``direction``."""
    _, _, yaw = attitude.as_euler("xyz")
    if direction is not None:
        yaw = np.arctan2(direction[1], direction[0])
    wanted = Rotation.from_euler("z", yaw)
    return TURN_GAIN_PER_S * (attitude.inv() * wanted).as_rotvec()


class DroneRace:
    """The opponents and the referee of one run (see module docs)."""

    def __init__(
        self,
        course: GateCourse,
        opponents: Sequence[RaceOpponent],
        laps: int,
        start_distance_m: float,
    ) -> None:
        self.opponents = {OPPONENT_KIND_PREFIX + o.name: o for o in opponents}
        self.referee = GateRace(course, laps, [PLAYER, *(o.name for o in opponents)])
        self._start_distance_m = start_distance_m
        self._home: NDArray[np.float64] | None = None
        self._player: Other | None = None

    @property
    def started(self) -> bool:
        return self.referee.start_s is not None

    def on_truth(
        self,
        time_s: float,
        position_m: NDArray[np.float64],
        velocity_world_mps: NDArray[np.float64],
    ) -> None:
        """The player's new true state; starts the race when they move."""
        self._player = (position_m, velocity_world_mps)
        if self._home is None:
            self._home = position_m.copy()
        # Sideways only: the drone sags a little when its motors start.
        moved = float(np.linalg.norm((position_m - self._home)[:2]))
        if not self.started and moved > self._start_distance_m:
            self.referee.start(time_s)
        self.referee.on_position(PLAYER, time_s, position_m)

    def on_opponent(self, kind: str, message: Any) -> OpponentState:
        """One opponent's position message (kind ``opponent:<name>``)."""
        opponent = self.opponents[kind]
        others = [
            (state.position_m, state.velocity_world_mps)
            for state in self.states()
            if state.name != opponent.name
        ]
        if self._player is not None:
            others.append(self._player)
        state = opponent.on_odometry(message, self.started, others)
        self.referee.on_position(
            opponent.name, state.sim_time_ns * 1e-9, state.position_m
        )
        return state

    def states(self) -> tuple[OpponentState, ...]:
        """The opponents' latest true states."""
        return tuple(o.state for o in self.opponents.values() if o.state is not None)

    def status(self) -> str:
        """One line for the keyboard window."""
        referee = self.referee
        if not self.started:
            return "Fly forward to start the race"
        place = f"{referee.ranking().index(PLAYER) + 1} of {len(self.opponents) + 1}"
        if referee.finished(PLAYER):
            return f"Finished! Place {place}. Esc to end"
        return (
            f"Lap {referee.lap(PLAYER)}/{referee.laps}, "
            f"gate {referee.next_gate(PLAYER)}, place {place}"
        )

    def summary(self) -> dict[str, Any]:
        """``summary.json.race``."""
        return self.referee.summary()


def build_race(
    settings: Mapping[str, Any], course: GateCourse | None, node: Any
) -> DroneRace | None:
    """The race of a scene with gates, or None for other scenes."""
    if course is None:
        return None
    race = settings["race"]
    opponents = [
        RaceOpponent(
            entry["name"],
            RacingLine(
                course.gates,
                entry["speed_mps"],
                entry["corner_accel_mps2"],
                entry["lateral_offset_m"],
            ),
            entry["corner_accel_mps2"],
            _publisher(node, OPPONENT_COMMAND_TOPIC.format(name=entry["name"])),
        )
        for entry in race["opponents"]
    ]
    return DroneRace(course, opponents, race["laps"], race["start_distance_m"])


def race_topics(settings: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """``(message type, topic, kind)`` of every opponent's position."""
    return [
        (
            "odometry_pb2.Odometry",
            OPPONENT_ODOMETRY_TOPIC.format(name=entry["name"]),
            OPPONENT_KIND_PREFIX + entry["name"],
        )
        for entry in settings["race"]["opponents"]
    ]


def _publisher(node: Any, topic: str) -> Publish:
    from gz.msgs10.twist_pb2 import Twist

    publisher = node.advertise(topic, Twist)

    def publish(linear: NDArray[np.float64], angular: NDArray[np.float64]) -> None:
        message = Twist()
        message.linear.x, message.linear.y, message.linear.z = map(float, linear)
        message.angular.x, message.angular.y, message.angular.z = map(float, angular)
        if not publisher.publish(message):
            raise RuntimeError(f"Unable to publish {topic}")

    return publish


def result_table(summary: Mapping[str, Any]) -> str:
    """The ranking as text, printed after the run."""
    lines = [f"Race over {summary['laps']} laps:"]
    for racer in summary["ranking"]:
        time_s, best = racer["total_time_s"], racer["best_lap_s"]
        result = "not finished" if time_s is None else f"{time_s:.2f} s"
        lap = "" if best is None else f", best lap {best:.2f} s"
        missed = racer["missed_gates"]
        lines.append(
            f"  {racer['place']}. {racer['name']}: {result}{lap}, "
            f"{racer['gates_passed']} gates" + (f", {missed} missed" if missed else "")
        )
    return "\n".join(lines)
