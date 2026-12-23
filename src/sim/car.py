"""Kinematic bicycle model with command delay and a safety watchdog."""
from __future__ import annotations

import math
from collections import deque

from src.core.config import CarConfig
from src.core.types import WHEEL_STRAIGHT, Pose

TIME_EPS = 1e-9


class CarModel:
    def __init__(self, config: CarConfig, pose: Pose) -> None:
        self._config = config
        self.pose = pose
        self.speed_cm_s = 0.0
        self.steer_rad = 0.0
        self.time_s = 0.0
        self._pending: deque[tuple[float, float, float]] = deque()
        self._wheel_pct, self._speed_pct = WHEEL_STRAIGHT, 0.0
        self._last_command_s = -math.inf

    def command(self, wheel_pct: float, speed_pct: float) -> None:
        if not (math.isfinite(wheel_pct) and math.isfinite(speed_pct)):
            raise ValueError("wheel and speed must be finite numbers")
        arrival = self.time_s + self._config.command_latency_s
        self._pending.append((arrival, _clamp(wheel_pct), _clamp(speed_pct)))

    def target_speed(self, speed_pct: float) -> float:
        if speed_pct < self._config.min_moving_speed_pct:
            return 0.0
        return self._config.max_speed_cm_s * speed_pct / 100.0

    def lose_speed(self, share: float) -> None:
        """A bump takes away this share of the current speed."""
        self.speed_cm_s *= 1.0 - share

    def step(self, dt: float) -> None:
        self.time_s += dt
        while self._pending and self._pending[0][0] <= self.time_s + TIME_EPS:
            self._last_command_s, self._wheel_pct, self._speed_pct = self._pending.popleft()
        timed_out = self.time_s - self._last_command_s > self._config.watchdog_s + TIME_EPS
        target_speed = 0.0 if timed_out else self.target_speed(self._speed_pct)
        c = self._config
        share = (self._wheel_pct - WHEEL_STRAIGHT) / WHEEL_STRAIGHT
        limit = c.max_steer_right_deg if share > 0 else c.max_steer_left_deg
        target_steer = math.radians(share * limit + c.steer_trim_deg)
        self.speed_cm_s += (target_speed - self.speed_cm_s) * _lag(dt, c.speed_time_constant_s)
        self.steer_rad += (target_steer - self.steer_rad) * _lag(dt, c.steer_time_constant_s)
        turn = self.speed_cm_s * math.tan(self.steer_rad) / c.wheelbase_cm * dt
        middle = self.pose.heading + turn / 2
        self.pose = Pose(self.pose.x + self.speed_cm_s * math.cos(middle) * dt,
                         self.pose.y + self.speed_cm_s * math.sin(middle) * dt,
                         self.pose.heading + turn)


def _clamp(value: float) -> float:
    return max(0.0, min(100.0, value))


def _lag(dt: float, time_constant: float) -> float:
    return 1.0 - math.exp(-dt / time_constant)
