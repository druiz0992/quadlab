"""Recording of a run's sensor-bus deliveries and truth for offline replay.

With ``algorithms.record_bus`` set to ``light`` (every stream except camera
and lidar) or ``all``, a Gazebo run writes ``replay.jsonl``:

- line 1, the header: format and version, the resolved settings, the true
  vehicle weight, and the ``AlgorithmContext`` the plug-ins were given.
  ``extra_context`` has the parts that ``AlgorithmContext`` itself does not
  write (``EXTRA_CONTEXT``), if the run has any: a car's wheels, the track;
- then events in the exact order the mission processed them:
  ``{"event": "sample", "kind", "now_ns", "sample"}`` for each sample the
  sensor bus delivered (``now_ns`` = bus time at delivery), and
  ``{"event": "truth", "sim_time_ns", "position_m", "velocity_mps",
  "quaternion_xyzw", "accel_bias_mps2", "gyro_bias_rad_s"}`` for each truth
  sample, with the effective IMU bias the metrics score against at that
  moment (evaluation only, see evaluation/imu_bias.py).

``robotlab-replay`` (experiments/harness/replay.py) feeds the samples to any
estimator and scores it against the truth exactly as the live run would.
Truth lines are never given to an estimator.
"""

from collections.abc import Mapping
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from numpy.typing import ArrayLike

from ...core.algorithms import AlgorithmContext
from ...core.measurements import EstimatedState, Sample
from ...core.serialization import decode, encode
from ...simulation.gazebo.config import RECORD_MODES

FORMAT = "robotlab-replay"
VERSION = 1
EXTRA_CONTEXT = ("wheeled", "track", "course")
HEAVY_STREAMS = frozenset({"camera", "lidar"})


def estimate_record(sample: Sample[EstimatedState]) -> dict[str, Any]:
    """One ``estimates.jsonl`` line (shared by live runs and replay).

    Blocks the estimator does not estimate, and an unreported covariance,
    are JSON null; the covariance covers the present blocks in order.
    """
    state = sample.payload
    return dict(
        sim_time_ns=sample.sim_time_ns,
        sequence=sample.sequence,
        stream_id=sample.stream_id,
        epoch=sample.epoch,
        frame_id=sample.frame_id,
        position_m=_listed(state.position_m),
        velocity_mps=_listed(state.velocity_mps),
        quaternion_xyzw=_listed(state.quaternion_xyzw),
        accel_bias_mps2=_listed(state.accel_bias_mps2),
        gyro_bias_rad_s=_listed(state.gyro_bias_rad_s),
        covariance=_listed(state.covariance),
        parents=sample.parents,
    )


def _listed(value: Any) -> Any:
    return None if value is None else value.tolist()


def recorded_context(header: Mapping[str, Any]) -> AlgorithmContext:
    """The ``AlgorithmContext`` of a recording, without its debug log."""
    extra = header.get("extra_context", {})
    return replace(
        decode(header["context"]), **{name: decode(extra[name]) for name in extra}
    )


def build_replay_recorder(
    output: Path,
    settings: dict[str, Any],
    context: AlgorithmContext,
    weight_n: float,
) -> "ReplayRecorder | None":
    """The recorder of a run in ``output``, or None if recording is off."""
    mode = settings["algorithms"]["record_bus"]
    if mode == "off":
        return None
    return ReplayRecorder(output / "replay.jsonl", mode, settings, context, weight_n)


class ReplayRecorder:
    """Write ``replay.jsonl`` (see module docs); ``mode`` is light or all."""

    def __init__(
        self,
        path: Path,
        mode: str,
        settings: dict[str, Any],
        context: AlgorithmContext,
        weight_n: float,
    ) -> None:
        if mode not in RECORD_MODES[1:]:
            raise ValueError(f"record_bus mode must be one of {RECORD_MODES[1:]}")
        self._mode = mode
        self._stream: TextIO = path.open("w")
        self.samples = 0
        self.truth_samples = 0
        self.skipped: dict[str, int] = {}
        extra = {
            name: encode(getattr(context, name))
            for name in EXTRA_CONTEXT
            if getattr(context, name) is not None
        }
        self._write(
            dict(
                format=FORMAT,
                version=VERSION,
                settings=settings,
                weight_n=weight_n,
                context=encode(context),
                **({"extra_context": extra} if extra else {}),
            )
        )

    def _write(self, record: dict[str, Any]) -> None:
        self._stream.write(json.dumps(record) + "\n")

    def on_sample(self, now_ns: int, kind: str, sample: Sample) -> None:
        """One sample as the bus delivered it."""
        if self._mode == "light" and kind in HEAVY_STREAMS:
            self.skipped[kind] = self.skipped.get(kind, 0) + 1
            return
        self.samples += 1
        self._write(
            dict(event="sample", kind=kind, now_ns=now_ns, sample=encode(sample))
        )

    def on_truth(
        self,
        sim_time_ns: int,
        position_m: ArrayLike,
        velocity_mps: ArrayLike,
        quaternion_xyzw: ArrayLike,
        imu_bias: tuple[ArrayLike, ArrayLike],
    ) -> None:
        """One truth sample with the effective IMU bias at that moment."""
        self.truth_samples += 1
        accel, gyro = imu_bias
        self._write(
            dict(
                event="truth",
                sim_time_ns=sim_time_ns,
                position_m=np.asarray(position_m, float).tolist(),
                velocity_mps=np.asarray(velocity_mps, float).tolist(),
                quaternion_xyzw=np.asarray(quaternion_xyzw, float).tolist(),
                accel_bias_mps2=np.asarray(accel, float).tolist(),
                gyro_bias_rad_s=np.asarray(gyro, float).tolist(),
            )
        )

    def close(self) -> None:
        self._stream.close()

    def summary(self) -> dict[str, Any]:
        return dict(
            mode=self._mode,
            samples=self.samples,
            truth_samples=self.truth_samples,
            skipped=self.skipped,
        )
