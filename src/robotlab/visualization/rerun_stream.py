"""The connection to Rerun that every view of a recording shares.

``RerunStream`` writes ``flight.rrd`` and, when asked, also streams to a
live viewer. It keeps the current simulation time and collects the numbers
shown as graphs, because sending them one by one is slow.
"""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

# Graph samples are sent together once they span this much simulated time.
# A live viewer therefore shows them up to this much later. Without a viewer
# nobody waits for them, and larger batches are faster and give smaller files.
LIVE_BATCH_PERIOD_SIM_S = 0.1
FILE_BATCH_PERIOD_SIM_S = 1.0


class ScalarBatch:
    """Buffer scalar samples per entity path and send them in columns.

    One ``rr.log`` per scalar cost ~30 µs (archetype construction); a
    250 Hz flight logs ~30 scalars per odometry period, enough to push the
    real-time mission loop behind Gazebo. Sending each path's buffered
    samples as one column keeps every sample and timestamp at a fraction of
    that cost; the viewer sees them up to ``period_sim_s`` later.

    ``send(path, times_s, values)`` receives samples in arrival order.
    A batch is flushed once a sample arrives ``period_sim_s`` or more after
    the batch's first sample, and by ``flush()`` (when the stream closes).
    """

    def __init__(
        self,
        send: Callable[[str, list[float], list[float]], None],
        period_sim_s: float = LIVE_BATCH_PERIOD_SIM_S,
    ) -> None:
        if not period_sim_s >= 0:
            raise ValueError("period_sim_s must be non-negative")
        self._send = send
        self._period_sim_s = period_sim_s
        self._series: dict[str, tuple[list[float], list[float]]] = {}
        self._batch_start_s: float | None = None

    def add(self, path: str, time_s: float, value: float) -> None:
        """Buffer one sample of ``path`` at simulation time ``time_s``."""
        times, values = self._series.setdefault(path, ([], []))
        times.append(time_s)
        values.append(float(value))
        if self._batch_start_s is None:
            self._batch_start_s = time_s
        elif time_s - self._batch_start_s >= self._period_sim_s:
            self.flush()

    def flush(self) -> None:
        """Send every buffered series and start a new batch."""
        series, self._series = self._series, {}
        self._batch_start_s = None
        for path, (times, values) in series.items():
            self._send(path, times, values)


class RerunStream:
    """Current time, shapes, and graph samples of one recording.

    ``rr`` is the ``rerun`` module (or a fake in tests). Set the time once,
    then log: everything logged afterwards belongs to that moment.
    """

    def __init__(
        self, rr: Any, batch_period_sim_s: float = LIVE_BATCH_PERIOD_SIM_S
    ) -> None:
        self.rr = rr
        self.time_s = 0.0
        self._scalars = ScalarBatch(self._send_scalars, batch_period_sim_s)

    def set_time(self, t: float) -> None:
        """Set the ``sim_time`` (s) of following logs, scalars included."""
        self.time_s = t
        self.rr.set_time("sim_time", duration=t)

    def log(self, path: str, shape: Any, *, static: bool = False) -> None:
        """Log a Rerun shape, image, or text. ``static`` shapes never change."""
        self.rr.log(path, shape, static=static)

    def scalar(self, path: str, value: float) -> None:
        """One graph sample at the current time."""
        self._scalars.add(path, self.time_s, value)

    def vector(
        self,
        path: str,
        values: Iterable[float],
        labels: Iterable[str] = ("x", "y", "z"),
    ) -> None:
        """One graph per component: ``imu/gyro/x``, ``imu/gyro/y``, ..."""
        for label, value in zip(labels, values):
            self.scalar(f"{path}/{label}", float(value))

    def flush(self) -> None:
        """Send the graph samples collected so far."""
        self._scalars.flush()

    def close(self) -> None:
        """Send what is left and finish the file."""
        self.flush()
        self.rr.disconnect()

    def _send_scalars(
        self, path: str, times_s: list[float], values: list[float]
    ) -> None:
        rr = self.rr
        rr.send_columns(
            path,
            indexes=[rr.TimeColumn("sim_time", duration=times_s)],
            columns=rr.Scalars.columns(scalars=values),
        )


def open_stream(
    output: Path, layout: Callable[[Any], Any], *, live: bool
) -> RerunStream:
    """Start ``output/flight.rrd``, and a viewer window when ``live``.

    ``layout(rerun.blueprint)`` returns the arrangement of the window.
    Needs the ``rerun`` package (the ``gazebo`` extra).
    """
    import rerun as rr
    import rerun.blueprint as blueprint

    rr.init("robotlab_gazebo")
    sinks: list[Any] = [rr.FileSink(str(output / "flight.rrd"))]
    if live:
        rr.spawn(connect=False)
        sinks.append(
            rr.GrpcSink("rerun+http://127.0.0.1:9876/proxy", flush_timeout_sec=2)
        )
    arrangement = layout(blueprint)
    rr.set_sinks(*sinks, default_blueprint=arrangement)
    # A default alone does not replace a layout cached by the viewer.
    rr.send_blueprint(arrangement, make_active=True, make_default=True)
    stream = RerunStream(
        rr, LIVE_BATCH_PERIOD_SIM_S if live else FILE_BATCH_PERIOD_SIM_S
    )
    stream.set_time(0.0)
    return stream
