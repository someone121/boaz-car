"""Contracts shared by the simulator, the replay mode and the real car (SRS 4.1).

World coordinates are in cm on the sheet: x to the right, y down, as in a photo
taken from above. A heading of 0 points along +x and grows when turning right.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

WHEEL_STRAIGHT = 50.0


class FrameSource(Protocol):
    def read(self) -> tuple[float, np.ndarray]:
        """Return (timestamp in seconds, BGR frame)."""
        ...

    def fps(self) -> float: ...


class Actuator(Protocol):
    def send(self, wheel_pct: float, speed_pct: float) -> None:
        """wheel_pct: 0-100, 50 is straight, above 50 is right. speed_pct: 0-100."""
        ...

    def stop(self) -> None: ...


@dataclass(frozen=True)
class Pose:
    """Position of the middle of the rear axle."""

    x: float
    y: float
    heading: float

    def forward(self) -> np.ndarray:
        return np.array([np.cos(self.heading), np.sin(self.heading)])

    def right(self) -> np.ndarray:
        return np.array([-np.sin(self.heading), np.cos(self.heading)])

    def position(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass(frozen=True)
class SimState:
    """Ground truth. For scoring and tests only: the driver must never read it."""

    time_s: float
    pose: Pose
    speed_cm_s: float
    progress_cm: float
    lateral_offset_cm: float
    laps: int
    lane_exit: bool
