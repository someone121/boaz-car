"""Contracts shared by the simulator, the replay mode and the real car (SRS 4.1).

World coordinates are in cm on the sheet: x to the right, y down, as in a photo
taken from above. A heading of 0 points along +x and grows when turning right.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.core.obstacle import Obstacle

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


class SimWorld(Protocol):
    """The simulator as the obstacle editor sees it."""

    def add_obstacle(self, obstacle: Obstacle) -> str:
        """Return the new obstacle's id. Raises PlacementError if it may not go there."""
        ...

    def remove_obstacle(self, obstacle_id: str) -> None: ...

    def clear_obstacles(self) -> None: ...

    def ground_truth(self) -> SimState: ...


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

    def to_world(self, floor: np.ndarray) -> np.ndarray:
        """(forward, right) points as seen from here -> world points."""
        return self.position() + floor[:, :1] * self.forward() + floor[:, 1:] * self.right()

    def to_local(self, points: np.ndarray) -> np.ndarray:
        """World points -> (forward, right) as seen from here."""
        steps = points - self.position()
        return np.column_stack([steps @ self.forward(), steps @ self.right()])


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
    collision: bool
