"""The recent past of a filter, so that a late reading can still be used.

**Example:** a GPS fix measured at 1.00 s arrives at 1.12 s. By then the
filter has already used IMU readings up to 1.12 s. ``FilterHistory`` puts the
fix where it belongs: it finds a saved copy of the filter from just before
1.00 s, and lists the readings to use again after it, now with the fix
between them. ``FilterNode`` (node.py) then runs that list.

A saved copy (``Checkpoint``) is made at most every ``CHECKPOINT_NS``, since
copying costs time; the readings in between are cheap to use again. Entries
older than ``max_late_ns`` are forgotten. The history itself never calls the
filter.
"""

from bisect import bisect_right
from collections.abc import Callable
import copy
from dataclasses import dataclass
from typing import Any, TypeAlias

StreamReference: TypeAlias = tuple[str, int]
CHECKPOINT_NS = 20_000_000


@dataclass(frozen=True)
class Reading:
    """One converted reading that the filter used: its stream ``kind``, the
    time it was measured, the filter's input type, and its bus reference."""

    kind: str
    sim_time_ns: int
    value: Any
    reference: StreamReference


@dataclass(frozen=True)
class Checkpoint:
    """A filter's complete state right after one reading: ``filter`` is a
    private copy, ``held`` the driving reading in use, ``time_ns`` its time."""

    filter: Any
    time_ns: int
    held: Reading


@dataclass
class _Entry:
    reading: Reading
    checkpoint: Checkpoint | None = None


class FilterHistory:
    """Readings and checkpoints of the last ``max_late_ns`` (module docs)."""

    def __init__(self, max_late_ns: int) -> None:
        if max_late_ns <= 0:
            raise ValueError("max_late_ns must be positive")
        self._max_late_ns = max_late_ns
        self._entries: list[_Entry] = []

    def record(self, reading: Reading, save: Callable[[], Checkpoint]) -> None:
        """Remember a reading that the filter has just used. Readings come in
        time order; ``save`` makes a checkpoint and is called when one is due."""
        entry = _Entry(reading)
        saved = self._last_checkpoint(len(self._entries))
        if saved is None or (
            reading.sim_time_ns - self._entries[saved].reading.sim_time_ns
            >= CHECKPOINT_NS
        ):
            entry.checkpoint = save()
        self._entries.append(entry)
        self._forget(reading.sim_time_ns - self._max_late_ns)

    def rewind(self, late: Reading) -> tuple[Checkpoint, list[Reading]] | None:
        """The checkpoint to go back to, and the readings to use after it.

        The list has ``late`` in its place (after others of the same time).
        These readings leave the history: record each again when it is used.
        None, with the history unchanged, when ``late`` is too old.
        """
        if not self._entries:
            return None
        newest_ns = self._entries[-1].reading.sim_time_ns
        if newest_ns - late.sim_time_ns > self._max_late_ns:
            return None
        place = bisect_right(
            self._entries, late.sim_time_ns, key=lambda e: e.reading.sim_time_ns
        )
        saved = self._last_checkpoint(place)
        if saved is None:
            return None
        checkpoint = self._entries[saved].checkpoint
        assert checkpoint is not None
        again = [entry.reading for entry in self._entries[saved + 1 :]]
        again.insert(place - saved - 1, late)
        del self._entries[saved + 1 :]
        return checkpoint, again

    def _last_checkpoint(self, end: int) -> int | None:
        """Index of the newest entry before ``end`` with a checkpoint."""
        for index in range(end - 1, -1, -1):
            if self._entries[index].checkpoint is not None:
                return index
        return None

    def _forget(self, oldest_ns: int) -> None:
        """Drop what no reading measured at or after ``oldest_ns`` needs."""
        keep = 0
        for index, entry in enumerate(self._entries):
            if entry.reading.sim_time_ns > oldest_ns:
                break
            if entry.checkpoint is not None:
                keep = index
        del self._entries[:keep]


def copy_filter(filter_: Any) -> Any:
    """An independent copy of ``filter_``; ValueError if it can't be copied."""
    try:
        return copy.deepcopy(filter_)
    except Exception as error:
        raise ValueError(
            f"{type(filter_).__name__} can't be copied ({error}). The filter is "
            "copied so that late readings can be used. Remove what can't be "
            'copied (an open file, a lock), or set "max_late_s": 0 to drop '
            "late readings instead"
        ) from error
