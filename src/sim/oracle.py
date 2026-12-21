"""A driver that cheats by using the true center line.

It only checks the simulator and shows what the car could do at best. The real
driver must work from camera frames.
"""
from __future__ import annotations

import numpy as np

from src.control.pure_pursuit import wheel_toward
from src.core.config import CarConfig
from src.core.types import SimState
from src.sim.track import Track


class OracleDriver:
    def __init__(self, car: CarConfig, track: Track, speed_pct: float,
                 lookahead_cm: float = 7.0) -> None:
        self._car, self._track = car, track
        self._speed_pct, self._lookahead_cm = speed_pct, lookahead_cm

    def decide(self, state: SimState) -> tuple[float, float]:
        line, pose = self._track.centerline, state.pose
        # Aim from where the car will be once this command arrives.
        ahead = self._lookahead_cm + state.speed_cm_s * self._car.command_latency_s
        goal = line[round((state.progress_cm + ahead) / self._track.step_cm) % len(line)]
        delta = goal - pose.position()
        wheel = wheel_toward(float(np.dot(delta, pose.forward())),
                             float(np.dot(delta, pose.right())),
                             self._car.wheelbase_cm, self._car.max_steer_left_deg,
                             self._car.max_steer_right_deg)
        return wheel, self._speed_pct
