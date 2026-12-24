"""Limits that decide whether a run went physically wrong.

The limits are apart from the detector (evaluation/health.py) because two
packages need them: the settings check them, and the detector uses them.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class HealthThresholds:
    """Detector limits (the drone config's ``health`` section).

    Units: degrees, seconds, metres, m/s; ``saturated_fraction`` is in
    (0, 1]; ``max_dropped_messages`` is a count. Invalid values raise
    ValueError.
    """

    flip_tilt_deg: float = 90.0
    flip_duration_s: float = 0.5
    hard_impact_speed_mps: float = 2.0
    impact_window_s: float = 0.1
    below_ground_margin_m: float = 0.1
    touchdown_gap_s: float = 0.5
    saturated_fraction: float = 0.5
    max_dropped_messages: int = 0
    no_liftoff_s: float = 1.0
    no_liftoff_thrust_ratio: float = 1.2
    tracking_lost_m: float = 2.0
    tracking_lost_s: float = 3.0

    def __post_init__(self) -> None:
        if not 0 < self.flip_tilt_deg <= 180:
            raise ValueError("health.flip_tilt_deg must be in (0, 180]")
        if self.no_liftoff_thrust_ratio <= 1:
            raise ValueError("health.no_liftoff_thrust_ratio must exceed 1")
        if not 0 < self.saturated_fraction <= 1:
            raise ValueError("health.saturated_fraction must be in (0, 1]")
        if self.max_dropped_messages != int(self.max_dropped_messages):
            raise ValueError("health.max_dropped_messages must be an integer")
        for item in fields(self):
            if getattr(self, item.name) < 0:
                raise ValueError(f"health.{item.name} must be nonnegative")

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any]) -> "HealthThresholds":
        """Build from a ``health`` config section; raises ValueError if invalid."""
        unknown = set(settings) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown health keys: {sorted(unknown)}")
        return cls(**settings)
