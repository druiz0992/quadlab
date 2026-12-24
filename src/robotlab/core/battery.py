"""State of the simulated battery.

It is apart from the battery model (simulation/battery.py) so that the
battery sensor can read it without depending on the simulator.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BatteryState:
    """Instantaneous pack state after the latest update."""

    soc: float  # State of charge, 0 (empty) to 1 (full)
    open_circuit_v: float
    terminal_v: float  # Loaded voltage seen by the motors
    current_a: float
    power_w: float  # Electrical power drawn
    energy_used_wh: float
    temperature_c: float = 25.0
