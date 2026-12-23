"""Turns the lane's center line and the obstacles seen on it into the path to drive."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from src.core.config import CarConfig, build_section
from src.core.types import Pose
from src.perception.obstacles import TrackedObstacle
from src.planning.behaviors import (AvoidanceConfig, Avoid, Behavior, Blockage, Cruise, Plan,
                                    Situation, SlowDown, Stop)

PATH_STEP_CM = 0.5
EXTEND_CM = 12.0
RAMP = "ramp"
# Parts of an obstacle that reach into the lane by less than this are measuring error.
MIN_OVERLAP_CM = 0.3
KEEP_SIDE_WEIGHT = 0.5
# Stop this much before the blind area under the camera, to see when the road is cleared.
BLIND_MARGIN_CM = 1.5
# The seen path is made of separate dashes, so its direction is measured over this length.
TANGENT_CM = 3.0


def load_avoidance_config(path: str | Path) -> AvoidanceConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return build_section(AvoidanceConfig, "avoidance", raw.get("avoidance"))


class Planner:
    """The first behavior that applies wins, so the order is the priority."""

    def __init__(self, config: AvoidanceConfig, car: CarConfig, lane_width_cm: float,
                 blind_cm: float = 0.0,
                 behaviors: Sequence[Behavior] = (Stop(), Avoid(), SlowDown(), Cruise())) -> None:
        """blind_cm: the nearest road the camera sees, measured from the rear axle."""
        self._config, self._car = config, car
        self._overhang = (car.length_cm - car.wheelbase_cm) / 2
        self._nose = car.wheelbase_cm + self._overhang
        self._stop_gap = max(config.stop_gap_cm, blind_cm + BLIND_MARGIN_CM - self._nose)
        self._half_lane = lane_width_cm / 2
        self._behaviors = behaviors
        self._last_shift = 0.0
        self._sides: dict[int, tuple[float, float]] = {}
        self.behavior: Behavior = behaviors[-1]

    def plan(self, path: np.ndarray, pose: Pose, speed_cm_s: float,
             obstacles: Sequence[TrackedObstacle]) -> Plan:
        """path and obstacles are in the same fixed coordinates as pose."""
        if not obstacles:
            self.behavior, self._last_shift, self._sides = self._behaviors[-1], 0.0, {}
            return Plan(path)
        path, tangent, along, given = _lane(path, pose.position())
        car, c = self._car, self._config
        blocking, ramp_ahead, sides = [], False, {}
        for obstacle in obstacles:
            place = self._in_lane(obstacle, path, tangent, along)
            if place is None:
                continue
            start, end, *sides[obstacle.number] = place
            if obstacle.kind == RAMP:
                ramp_ahead |= start < c.react_cm and end > -car.wheelbase_cm
            elif end > -self._overhang:  # otherwise the whole car is past it
                blocking.append(place)
        self._sides = sides
        situation = Situation(
            path, tangent, along, self._blockages(blocking, tangent, along), ramp_ahead,
            self._nose,
            speed_cm_s * (car.command_latency_s + car.speed_time_constant_s), self._stop_gap, c)
        self.behavior = next(b for b in self._behaviors if b.applies(situation))
        plan = self.behavior.plan(situation)
        # The straight ends only helped to place the obstacles. Nobody has seen road there.
        return replace(plan, path=plan.path[given], behavior=self.behavior.name)

    def _in_lane(self, obstacle: TrackedObstacle, path: np.ndarray, tangents: np.ndarray,
                 along: np.ndarray) -> tuple[float, float, float, float] | None:
        """(start, end, left, right) in lane coordinates, or None if it is not in our lane."""
        steps = obstacle.outline[:, None] - path[None]
        nearest = np.linalg.norm(steps, axis=2).argmin(1)
        tangent = tangents[nearest]
        step = steps[np.arange(len(nearest)), nearest]
        across = -tangent[:, 1] * step[:, 0] + tangent[:, 0] * step[:, 1]
        past_end = np.abs((step * tangent).sum(1)) > 2 * PATH_STEP_CM
        inside = (np.abs(across) < self._half_lane) & ~past_end
        known = self._sides.get(obstacle.number)
        if known is not None and along[nearest].min() < self._config.hold_cm:
            # Beside the car the road is out of view, so what was seen from afar is better.
            inside[:] = True
            left, right = known
        elif not inside.any() or np.ptp(across[inside]) < MIN_OVERLAP_CM:
            return None
        else:
            left, right = float(across[inside].min()), float(across[inside].max())
            if known is not None:
                left, right = (left + known[0]) / 2, (right + known[1]) / 2
        where = along[nearest[inside]]
        start = float(where.min())
        # Only the near side is visible, so allow for some length behind it.
        end = max(float(where.max()), start + self._config.assumed_length_cm)
        return start, end, left, right

    def _blockages(self, places: list[tuple[float, float, float, float]], tangent: np.ndarray,
                   along: np.ndarray) -> tuple[Blockage, ...]:
        groups: list[list[tuple[float, float, float, float]]] = []
        for place in sorted(places):
            if groups and place[0] - max(p[1] for p in groups[-1]) < self._config.join_cm:
                groups[-1].append(place)
            else:
                groups.append([place])
        blockages = []
        for group in groups:
            start, end = group[0][0], max(p[1] for p in group)
            # The rear axle follows the path, so in a bend the front corner swings outward. What
            # counts is the bend under the axle, from when the nose reaches the obstacle.
            swing = self._nose ** 2 / 2 * _curvature(tangent, along, start - self._nose, end)
            shift = self._shift([(p[2], p[3]) for p in group], max(0.0, swing), max(0.0, -swing))
            blockages.append(Blockage(start, end, shift))
        self._last_shift = next((b.shift_cm for b in blockages if b.shift_cm is not None), 0.0)
        return tuple(blockages)

    def _shift(self, blocked: list[tuple[float, float]], extra_left: float,
               extra_right: float) -> float | None:
        """Smallest move aside that fits the car, preferring the side already chosen."""
        c, half_car = self._config, self._car.width_cm / 2
        roomy, tight, edge = [], [], -self._half_lane
        for left, right in [*sorted(blocked), (self._half_lane, self._half_lane)]:
            # Where the middle of the car may be if it touches the sides of this gap.
            low, high = edge + half_car + extra_left, left - half_car - extra_right
            if high - low >= 2 * c.clearance_cm:
                roomy.append(min(max(0.0, low + c.clearance_cm), high - c.clearance_cm))
            elif high - low >= 2 * c.min_clearance_cm:
                tight.append((low + high) / 2)
            edge = max(edge, right)
        return min(roomy or tight, default=None,
                   key=lambda s: abs(s) + KEEP_SIDE_WEIGHT * abs(s - self._last_shift))


def _lane(path: np.ndarray, car: np.ndarray
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The path evenly spaced and continued straight at both ends.

    Returns points, unit directions, distance along the path (0 beside the car), and which
    points belong to the path that was given.
    """
    path = _even(path)
    reach = min(len(path) - 1, round(TANGENT_CM / PATH_STEP_CM))
    path = _even(np.vstack([path[0] - EXTEND_CM * _unit(path[reach] - path[0]), path,
                            path[-1] + EXTEND_CM * _unit(path[-1] - path[-1 - reach])]))
    padded = np.arange(len(path))
    half = round(TANGENT_CM / PATH_STEP_CM / 2)
    chord = path[np.minimum(padded + half, len(path) - 1)] - path[np.maximum(padded - half, 0)]
    tangent = chord / np.maximum(np.linalg.norm(chord, axis=1, keepdims=True), 1e-9)
    s = PATH_STEP_CM * padded
    given = (s >= EXTEND_CM) & (s <= s[-1] - EXTEND_CM)
    return path, tangent, s - s[np.linalg.norm(path - car, axis=1).argmin()], given


def _even(path: np.ndarray) -> np.ndarray:
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    targets = np.arange(0, s[-1] + PATH_STEP_CM / 2, PATH_STEP_CM)
    return np.column_stack([np.interp(targets, s, path[:, k]) for k in range(2)])


def _curvature(tangent: np.ndarray, along: np.ndarray, start: float, end: float) -> float:
    """Average bend in 1/cm between two places on the path, positive to the right."""
    inside = tangent[(along >= start) & (along <= end)]
    if len(inside) < 2:
        return 0.0
    first, last = inside[0], inside[-1]
    turn = np.arctan2(first[0] * last[1] - first[1] * last[0], first @ last)
    return float(turn / ((len(inside) - 1) * PATH_STEP_CM))


def _unit(step: np.ndarray) -> np.ndarray:
    return step / max(float(np.linalg.norm(step)), 1e-9)
