"""What the pilot asks for: forward speed, climb, and turning."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class FlightCommand:
    """Pilot sticks: speeds in m/s, turning in rad/s (positive: left)."""

    forward_mps: float = 0.0
    yaw_rate_rps: float = 0.0
    climb_mps: float = 0.0

    @classmethod
    def from_keys(
        cls, keys: Collection[str], rates: Mapping[str, float] | None = None
    ) -> "FlightCommand":
        rates = rates or dict(forward_mps=1.0, yaw_rate_rad_s=0.7, climb_mps=0.6)
        return cls(
            rates["forward_mps"] * (("Up" in keys) - ("Down" in keys)),
            rates["yaw_rate_rad_s"] * (("Left" in keys) - ("Right" in keys)),
            rates["climb_mps"] * (("q" in keys) - ("a" in keys)),
        )
