"""Drives by camera only.

Follow the center dashes; if they are out of view, stay half a lane from a solid line; if
that is hidden too, follow the last seen path for a moment; otherwise stop.
With a planner, obstacles seen on the way are avoided too.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from src.control.pure_pursuit import wheel_toward
from src.core.config import CameraConfig, CarConfig, build_section
from src.core.types import WHEEL_STRAIGHT, Pose
from src.perception.bev import BirdsEyeView
from src.perception.lane import LaneDetector, LaneEstimate
from src.perception.obstacles import (DetectionConfig, ObstacleDetector, ObstacleTracker,
                                      TrackedObstacle, load_detection_config)
from src.planning.behaviors import AvoidanceConfig, Plan
from src.planning.planner import Planner, load_avoidance_config
from src.sim.car import CarModel

SINGLE_DASH_TOLERANCE_CM = 2.0
KEEP_BEHIND_CM = 6.0
CORNER_SIDE_SHARE = 0.35
MIN_GOAL_SHARE = 0.6


@dataclass(frozen=True)
class DriverConfig:
    speed_pct: float
    corner_speed_pct: float
    lookahead_cm: float
    min_confidence: float
    memory_s: float
    lane_width_cm: float

    def __post_init__(self) -> None:
        if min(self.lookahead_cm, self.memory_s, self.lane_width_cm) <= 0:
            raise ValueError("driver look-ahead, memory and lane width must be positive")
        if not 0 <= self.corner_speed_pct <= self.speed_pct <= 100:
            raise ValueError("driver speeds must satisfy 0 <= corner_speed_pct <= speed_pct <= 100")


def load_driver_config(path: str | Path) -> DriverConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return build_section(DriverConfig, "driver", raw.get("driver"))


@dataclass(frozen=True)
class ObstacleSettings:
    detection: DetectionConfig
    avoidance: AvoidanceConfig


def load_obstacle_settings(path: str | Path) -> ObstacleSettings:
    return ObstacleSettings(load_detection_config(path), load_avoidance_config(path))


def with_speed(settings: DriverConfig, speed_pct: float, car: CarConfig) -> DriverConfig:
    """The same settings at another speed. Corners slow down in proportion."""
    corner = settings.corner_speed_pct / max(settings.speed_pct, 1e-6) * speed_pct
    # Below its minimum command the car does not move at all.
    corner = min(speed_pct, max(corner, car.min_moving_speed_pct))
    return replace(settings, speed_pct=speed_pct, corner_speed_pct=corner)


class LaneDriver:
    """Keeps its own guess of how the car moved, from the commands it sent.

    The guess is used only to carry the last seen path over short gaps and to aim
    from where the car will be when the command arrives.
    """

    def __init__(self, config: DriverConfig, car: CarConfig, camera: CameraConfig,
                 obstacles: ObstacleSettings | None = None) -> None:
        """Without obstacle settings this is the Exercise 4 driver, which ignores them."""
        self._config, self._car = config, car
        self._detector = LaneDetector(camera, config.lane_width_cm)
        self._motion = CarModel(car, Pose(0, 0, 0))
        self._path = np.empty((0, 2))
        self._seen_s = -math.inf
        self.estimate = LaneEstimate(np.empty((0, 2)))
        self.mode = "stop"
        self.goal: np.ndarray | None = None  # (forward, right) in cm, for telemetry
        self._planner: Planner | None = None
        if obstacles is not None:
            self._obstacle_detector = ObstacleDetector(obstacles.detection, camera)
            blind_cm = BirdsEyeView(camera, (camera.width_px, camera.height_px)).nearest_cm()
            self._tracker = ObstacleTracker(obstacles.detection, camera)
            self._planner = Planner(obstacles.avoidance, car, config.lane_width_cm, blind_cm)
        self._plan = Plan(self._path)

    def decide(self, time_s: float, frame: np.ndarray) -> tuple[float, float]:
        """Return (wheel %, speed %) for a frame taken at time_s."""
        if time_s > self._motion.time_s:
            self._motion.step(time_s - self._motion.time_s)
        self.estimate = self._look(frame)
        if self._is_trusted(self.estimate):
            self._remember(self.estimate)
            self._seen_s = time_s
        wheel, speed = self._steer(time_s)
        self._motion.command(wheel, speed)
        return wheel, speed

    def view(self, frame: np.ndarray) -> BirdsEyeView:
        return self._detector.view(frame)

    @property
    def obstacles(self) -> list[TrackedObstacle]:
        return self._tracker.confirmed if self._planner else []

    @property
    def nearest_obstacle(self) -> TrackedObstacle | None:
        here = self._motion.pose.position()
        return min(self.obstacles, default=None,
                   key=lambda o: np.linalg.norm(o.outline - here, axis=1).min())

    @property
    def behavior(self) -> str:
        if self.mode == "stop":
            return "stop"
        return self._plan.behavior

    def _look(self, frame: np.ndarray) -> LaneEstimate:
        if self._planner is None:
            return self._detector.detect(frame)
        view = self.view(frame)
        flat = view.warp(frame)
        found, covered = self._obstacle_detector.detect(frame, view)
        self._tracker.update(found, self._motion.pose, view)
        return self._detector.detect_flat(flat, covered)

    def _is_trusted(self, estimate: LaneEstimate) -> bool:
        if not estimate.found:
            return False
        if estimate.confidence >= self._config.min_confidence:
            return True
        if len(self._path) == 0:
            return False
        seen = self._motion.pose.to_world(estimate.path)
        gaps = np.linalg.norm(seen[:, None] - _densify(self._path)[None], axis=2).min(1)
        return bool(gaps.max() < SINGLE_DASH_TOLERANCE_CM)

    def _remember(self, estimate: LaneEstimate) -> None:
        """Newly seen path, plus the stretch right before it that is now out of view."""
        seen = self._motion.pose.to_world(estimate.path)
        if len(self._path):
            old = _densify(self._path)
            join = int(np.linalg.norm(old - seen[0], axis=1).argmin())
            if np.linalg.norm(old[join] - seen[0]) < SINGLE_DASH_TOLERANCE_CM:
                before = old[:join]
                near = np.linalg.norm(before - self._motion.pose.position(), axis=1)
                start = int(near.argmin()) if len(before) else 0
                seen = np.vstack([before[max(0, start - round(KEEP_BEHIND_CM)):], seen])
                if estimate.confidence < self._config.min_confidence:
                    # One dash confirms the remembered path but says nothing beyond it.
                    beyond = int(np.linalg.norm(old - seen[-1], axis=1).argmin()) + 1
                    seen = np.vstack([seen, old[beyond:]])
        self._path = seen

    def _steer(self, time_s: float) -> tuple[float, float]:
        goal = self.goal = self._choose_goal(time_s)
        if goal is None:
            self.mode = "stop"
            return WHEEL_STRAIGHT, 0.0
        wheel = wheel_toward(float(goal[0]), float(goal[1]), self._car.wheelbase_cm,
                             self._car.max_steer_left_deg, self._car.max_steer_right_deg)
        slow = self.mode != "chain" or abs(goal[1]) > CORNER_SIDE_SHARE * np.linalg.norm(goal)
        speed = self._config.corner_speed_pct if slow else self._config.speed_pct
        return wheel, min(speed, self._plan.speed_limit_pct)

    def _choose_goal(self, time_s: float) -> np.ndarray | None:
        """Fresh dashes first, then a solid line, then the remembered path."""
        pose = self._arrival_pose()
        remembered = None
        if time_s - self._seen_s <= self._config.memory_s:
            remembered = self._goal(self._path, pose)
        if remembered is not None and time_s == self._seen_s:
            self.mode = "chain"
            return remembered
        plan = self._plan
        wall = self.estimate.wall_path
        if wall is not None and len(wall) >= 2:
            goal = self._goal(self._motion.pose.to_world(wall), pose)
            if goal is not None:
                self.mode = "wall"
                return goal
        self._plan = plan  # the solid line was no use, so its plan does not count either
        self.mode = "memory"
        return remembered

    def _arrival_pose(self) -> Pose:
        """Where the car will be when the command sent now takes effect."""
        future = copy.deepcopy(self._motion)
        future.step(self._car.command_latency_s or 1e-6)
        return future.pose

    def _goal(self, path: np.ndarray, pose: Pose) -> np.ndarray | None:
        """First point at the look-ahead distance, past the point nearest the car.

        None if the path ends well before that distance.
        """
        if len(path) < 2:
            return None
        if self._planner is not None:
            self._plan = self._planner.plan(path, self._motion.pose, self._motion.speed_cm_s,
                                            self.obstacles)
            path = self._plan.path
        path = _densify(path)
        distance = np.linalg.norm(path - pose.position(), axis=1)
        nearest = int(distance.argmin())
        far = np.nonzero(distance[nearest:] >= self._config.lookahead_cm)[0]
        index = nearest + int(far[0]) if len(far) else len(path) - 1
        step = path[index] - pose.position()
        goal = np.array([step @ pose.forward(), step @ pose.right()])
        too_short = distance[index] < MIN_GOAL_SHARE * self._config.lookahead_cm
        return None if too_short or goal[0] <= 0 else goal


def _densify(path: np.ndarray, step_cm: float = 1.0) -> np.ndarray:
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    targets = np.linspace(0, s[-1], max(2, round(s[-1] / step_cm) + 1))
    return np.column_stack([np.interp(targets, s, path[:, k]) for k in range(2)])
