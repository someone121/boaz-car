"""The one place that turns a label such as "tree" into an obstacle."""
from __future__ import annotations

from src.core.obstacle import Obstacle
from src.sim.obstacles import Barrier, Ramp, Tree

KINDS: dict[str, type[Obstacle]] = {cls.kind: cls for cls in (Tree, Ramp, Barrier)}


def create_obstacle(kind: str, x: float, y: float, w: float, h: float) -> Obstacle:
    if kind not in KINDS:
        raise ValueError(f"unknown obstacle '{kind}', choose from {sorted(KINDS)}")
    return KINDS[kind](float(x), float(y), float(w), float(h))
