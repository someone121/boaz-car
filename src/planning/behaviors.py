"""What the car does about the obstacles ahead. Each behavior is one class (Strategy)."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

ACTIVE_SHIFT_CM = 0.3


@dataclass(frozen=True)
class AvoidanceConfig:
    clearance_cm: float
    min_clearance_cm: float
    hold_cm: float
    approach_cm: float
    return_cm: float
    join_cm: float
    assumed_length_cm: float
    react_cm: float
    stop_gap_cm: float
    avoid_speed_pct: float
    ramp_speed_pct: float

    def __post_init__(self) -> None:
        if min(self.min_clearance_cm, self.join_cm, self.stop_gap_cm, self.hold_cm) < 0:
            raise ValueError("avoidance distances cannot be negative")
        if self.min_clearance_cm > self.clearance_cm:
            raise ValueError("avoidance.min_clearance_cm cannot be above clearance_cm")
        if min(self.approach_cm, self.return_cm, self.react_cm, self.assumed_length_cm,
               self.avoid_speed_pct, self.ramp_speed_pct) <= 0:
            raise ValueError("avoidance lengths and speeds must be positive")


@dataclass(frozen=True)
class Blockage:
    """Obstacles close enough together to be passed as one.

    start_cm and end_cm are measured along the path from the car's rear axle. shift_cm is
    how far to move aside, positive to the right, or None if there is no room.
    """

    start_cm: float
    end_cm: float
    shift_cm: float | None


@dataclass(frozen=True)
class Situation:
    path: np.ndarray       # center line, evenly spaced points
    tangent: np.ndarray    # unit direction of the road at each point
    along_cm: np.ndarray   # position of each path point, 0 beside the rear axle
    blockages: tuple[Blockage, ...]
    ramp_ahead: bool
    nose_cm: float         # rear axle to front bumper
    braking_cm: float
    stop_gap_cm: float
    config: AvoidanceConfig


@dataclass(frozen=True)
class Plan:
    path: np.ndarray
    speed_limit_pct: float = math.inf
    behavior: str = "cruise"


class Behavior(ABC):
    name: ClassVar[str]

    @abstractmethod
    def applies(self, situation: Situation) -> bool: ...

    @abstractmethod
    def plan(self, situation: Situation) -> Plan: ...


class Stop(Behavior):
    """No room on either side: stand still in front of it."""

    name: ClassVar[str] = "stop"

    def applies(self, situation: Situation) -> bool:
        reach = situation.nose_cm + situation.stop_gap_cm + situation.braking_cm
        return any(b.shift_cm is None and b.start_cm <= reach for b in situation.blockages)

    def plan(self, situation: Situation) -> Plan:
        return Plan(shifted_path(situation), 0.0)


class Avoid(Behavior):
    """Move the path aside, and slow down until the obstacle is behind."""

    name: ClassVar[str] = "avoid"

    def applies(self, situation: Situation) -> bool:
        return any((b.shift_cm is None or abs(b.shift_cm) > ACTIVE_SHIFT_CM)
                   and b.start_cm < situation.config.react_cm for b in situation.blockages)

    def plan(self, situation: Situation) -> Plan:
        c = situation.config
        limit = min(c.avoid_speed_pct, c.ramp_speed_pct if situation.ramp_ahead else math.inf)
        return Plan(shifted_path(situation), limit)


class SlowDown(Behavior):
    """A ramp: drive over it at the allowed speed."""

    name: ClassVar[str] = "slow_down"

    def applies(self, situation: Situation) -> bool:
        return situation.ramp_ahead

    def plan(self, situation: Situation) -> Plan:
        return Plan(shifted_path(situation), situation.config.ramp_speed_pct)


class Cruise(Behavior):
    """Nothing nearby: the center line, as in Exercise 4."""

    name: ClassVar[str] = "cruise"

    def applies(self, situation: Situation) -> bool:
        return True

    def plan(self, situation: Situation) -> Plan:
        return Plan(shifted_path(situation))


def shifted_path(situation: Situation) -> np.ndarray:
    """The center line, moved aside next to every blockage that has room."""
    c = situation.config
    knots: list[tuple[float, float]] = []
    for blockage in situation.blockages:
        if blockage.shift_cm is None:
            break  # It will not get past this one.
        start = blockage.start_cm - situation.nose_cm - c.approach_cm
        end = blockage.end_cm + c.return_cm
        if knots and knots[-1][0] >= start:
            knots.pop()  # No space to return to the center in between: go straight across.
        else:
            knots.append((start, 0.0))
        # The nose gets there before the rear axle does.
        first = max(blockage.start_cm - situation.nose_cm, knots[-1][0] if knots else -math.inf)
        knots += [(first, blockage.shift_cm), (max(first, blockage.end_cm), blockage.shift_cm),
                  (end, 0.0)]
    if not knots:
        return situation.path
    along, shift = np.array(knots).T
    moved = np.interp(situation.along_cm, along, shift, left=0.0, right=0.0)
    tangent = situation.tangent
    return situation.path + moved[:, None] * np.column_stack([-tangent[:, 1], tangent[:, 0]])
