"""What every obstacle has in common (SRS 4.1). The kinds themselves are in src/sim/obstacles.py."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Protocol

import numpy as np

Color = tuple[int, int, int]


class Canvas(Protocol):
    def face(self, corners: np.ndarray, color: Color) -> None:
        """Paint a flat convex face. corners: (x, y, height above the sheet) in cm."""
        ...


@dataclass(frozen=True)
class Obstacle(ABC):
    """x, y: middle of the base on the sheet. w: size across the road, h: size along it, in cm.

    heading is the direction of the road there. The simulator fills it in when the
    obstacle is added.
    """

    kind: ClassVar[str]

    x: float
    y: float
    w: float
    h: float
    heading: float = 0.0

    def __post_init__(self) -> None:
        if not all(map(math.isfinite, (self.x, self.y, self.w, self.h, self.heading))):
            raise ValueError("obstacle position and size must be finite numbers")
        if min(self.w, self.h) <= 0:
            raise ValueError("obstacle size must be positive")

    @abstractmethod
    def blocks_path(self) -> bool:
        """True if touching it is a collision."""

    @abstractmethod
    def speed_limit(self) -> float | None:
        """Highest Speed % for driving over it, or None if there is no limit."""

    @abstractmethod
    def render(self, canvas: Canvas) -> None:
        """Paint the faces of the obstacle, the top ones last."""

    def footprint(self) -> np.ndarray:
        """Corners of the base on the sheet, (4, 2) in cm."""
        return self.solid([(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)])[:, :2]

    def solid(self, corners: list[tuple[float, float, float]]) -> np.ndarray:
        """(share of w across, share of h along, height in cm) -> world (x, y, height)."""
        across, along, up = np.array(corners, float).T
        across, along = across * self.w, along * self.h
        cos, sin = math.cos(self.heading), math.sin(self.heading)
        return np.column_stack([self.x + along * cos - across * sin,
                                self.y + along * sin + across * cos, up])
