"""The obstacle kinds.

To add one: write a class here and register it in src/editor/obstacle_factory.py.
Each kind has one hue, and shading only makes it darker. The hues were picked because they are
almost absent from all recordings of the real sheets (FR-SIM2). The driver looks for the same
hues, see `detection` in configs/driver.yaml.
"""
from __future__ import annotations

import math
from typing import ClassVar

from src.core.obstacle import Canvas, Color, Obstacle

TEAL: Color = (160, 210, 25)
BLUE: Color = (225, 45, 45)
VIOLET: Color = (220, 40, 160)


def _shade(color: Color, brightness: float) -> Color:
    return tuple(round(c * brightness) for c in color)


class Tree(Obstacle):
    """A cone, like a fir tree."""

    kind: ClassVar[str] = "tree"
    HEIGHT_CM = 7.0
    SIDES = 14

    def blocks_path(self) -> bool:
        return True

    def speed_limit(self) -> float | None:
        return None

    def render(self, canvas: Canvas) -> None:
        angles = [2 * math.pi * k / self.SIDES for k in range(self.SIDES + 1)]
        for a, b in zip(angles, angles[1:]):
            face = self.solid([(math.cos(a) / 2, math.sin(a) / 2, 0),
                               (math.cos(b) / 2, math.sin(b) / 2, 0), (0, 0, self.HEIGHT_CM)])
            canvas.face(face, _shade(TEAL, 0.8 + 0.2 * math.cos(a)))


class Barrier(Obstacle):
    """A plain box."""

    kind: ClassVar[str] = "barrier"
    HEIGHT_CM = 4.0

    def blocks_path(self) -> bool:
        return True

    def speed_limit(self) -> float | None:
        return None

    def render(self, canvas: Canvas) -> None:
        base = [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]
        for k in range(4):
            (ax, ay), (bx, by) = base[k], base[(k + 1) % 4]
            canvas.face(self.solid([(ax, ay, 0), (bx, by, 0), (bx, by, self.HEIGHT_CM),
                                    (ax, ay, self.HEIGHT_CM)]), _shade(BLUE, 1 - 0.2 * (k % 2)))
        canvas.face(self.solid([(*p, self.HEIGHT_CM) for p in base]), _shade(BLUE, 0.9))


class Ramp(Obstacle):
    """A low ridge across the road. The car may drive over it, slowly."""

    kind: ClassVar[str] = "ramp"
    HEIGHT_CM = 0.8
    SPEED_LIMIT_PCT = 20.0

    def blocks_path(self) -> bool:
        return False

    def speed_limit(self) -> float | None:
        return self.SPEED_LIMIT_PCT

    def render(self, canvas: Canvas) -> None:
        top = [(-.5, 0, self.HEIGHT_CM), (.5, 0, self.HEIGHT_CM)]
        for side in (-.5, .5):
            canvas.face(self.solid([(side, -.5, 0), (side, .5, 0), (side, 0, self.HEIGHT_CM)]),
                        _shade(VIOLET, 0.8))
        for end, brightness in ((.5, 0.9), (-.5, 1.0)):
            canvas.face(self.solid([(-.5, end, 0), (.5, end, 0), *reversed(top)]),
                        _shade(VIOLET, brightness))
