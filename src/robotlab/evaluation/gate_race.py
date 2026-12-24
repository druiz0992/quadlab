"""The referee of a drone race: gates, laps, and ranking.

It looks only at true positions, and never influences a flight. The rules:

- gates count only in order, in the right direction, and through the opening;
- flying past the next gate beside its opening is a miss: turn round and fly
  through it;
- passing the last gate completes a lap;
- the ranking is by gates passed; with equal gates, whoever got there first.

Times are seconds since the start of the race.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..core.gates import GateCourse

# A pass beside the opening counts as a miss only within this distance of the
# gate's centre (m); farther away it is just another part of the course.
MISS_DISTANCE_M = 8.0


@dataclass
class _Racer:
    gates_passed: int = 0
    missed_gates: int = 0
    last_gate_s: float = 0.0
    lap_times_s: list[float] = field(default_factory=list)
    previous: tuple[float, NDArray[np.float64]] | None = None


class GateRace:
    """Follows every racer in ``names`` over ``laps`` laps (see module docs)."""

    def __init__(self, course: GateCourse, laps: int, names: Iterable[str]) -> None:
        if laps < 1:
            raise ValueError("A race needs at least one lap")
        self.course, self.laps = course, laps
        self.start_s: float | None = None
        self._racers = {name: _Racer() for name in names}

    def start(self, time_s: float) -> None:
        """Start the clock; positions before this do not count."""
        self.start_s = time_s

    def on_position(
        self, name: str, time_s: float, position_m: NDArray[np.float64]
    ) -> None:
        """New true position (m, world) of a racer at simulation ``time_s``."""
        racer = self._racers[name]
        previous, racer.previous = racer.previous, (time_s, position_m.copy())
        if self.start_s is None or previous is None or self.finished(name):
            return
        gate = self.course.gates[racer.gates_passed % len(self.course.gates)]
        crossing = gate.crossing(previous[1], position_m)
        if crossing is None:
            return
        if crossing.inside:
            passed_s = previous[0] + crossing.fraction * (time_s - previous[0])
            self._pass_gate(racer, passed_s - self.start_s)
        elif crossing.miss_distance_m <= MISS_DISTANCE_M:
            racer.missed_gates += 1

    def _pass_gate(self, racer: _Racer, time_s: float) -> None:
        racer.gates_passed += 1
        racer.last_gate_s = time_s
        if racer.gates_passed % len(self.course.gates) == 0:
            racer.lap_times_s.append(time_s - sum(racer.lap_times_s))

    def finished(self, name: str) -> bool:
        """Whether this racer has flown every lap."""
        return len(self._racers[name].lap_times_s) >= self.laps

    def next_gate(self, name: str) -> int:
        """Number of the gate this racer must fly through next, from 1."""
        return self._racers[name].gates_passed % len(self.course.gates) + 1

    def lap(self, name: str) -> int:
        """The lap this racer is flying, from 1 to ``laps``."""
        return min(len(self._racers[name].lap_times_s) + 1, self.laps)

    def ranking(self) -> list[str]:
        """Names from first to last."""

        def key(name: str) -> tuple[int, float]:
            racer = self._racers[name]
            return -racer.gates_passed, racer.last_gate_s

        return sorted(self._racers, key=key)

    def summary(self) -> dict[str, Any]:
        """``summary.json.race``: the result, best racer first."""
        return dict(
            laps=self.laps,
            gates=len(self.course.gates),
            started=self.start_s is not None,
            ranking=[
                self._result(place, name)
                for place, name in enumerate(self.ranking(), start=1)
            ],
        )

    def _result(self, place: int, name: str) -> dict[str, Any]:
        racer = self._racers[name]
        return dict(
            place=place,
            name=name,
            finished=self.finished(name),
            total_time_s=racer.last_gate_s if self.finished(name) else None,
            lap_times_s=list(racer.lap_times_s),
            best_lap_s=min(racer.lap_times_s, default=None),
            gates_passed=racer.gates_passed,
            missed_gates=racer.missed_gates,
        )
