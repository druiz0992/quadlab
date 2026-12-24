"""True state of another vehicle in a race, as a controller sees it."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class OpponentState:
    """Ground-truth state of another vehicle (simulator truth, labelled as
    such: a stand-in for perception) at ``sim_time_ns``; world ENU, xyzw."""

    name: str
    sim_time_ns: int
    position_m: NDArray[np.float64]
    velocity_world_mps: NDArray[np.float64]
    quaternion_xyzw: NDArray[np.float64]
    body_rates_rad_s: NDArray[np.float64]
