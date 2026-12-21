"""The simulator: gives camera frames and takes commands, like the real car."""
from __future__ import annotations

import cv2
import numpy as np

from src.core.config import SimConfig
from src.core.types import WHEEL_STRAIGHT, Pose, SimState
from src.sim.camera import GroundCamera
from src.sim.car import CarModel
from src.sim.track import Track

SHEET_PX_PER_CM = 20.0
PHYSICS_STEPS_PER_FRAME = 8
PROGRESS_SEARCH_CM = 10.0


class Simulator:
    """Implements both FrameSource and Actuator.

    Time is simulated: each read() moves the world by one camera frame, so the
    same config, track and commands always give the same run.
    """

    def __init__(self, config: SimConfig, track: Track) -> None:
        self.config = self._config = config
        self._track = track
        self._camera = GroundCamera(config.camera)
        self._sheet = track.render(SHEET_PX_PER_CM)
        self.reset()

    def reset(self) -> None:
        start = self._track.centerline[0]
        pose = Pose(float(start[0]), float(start[1]), float(self._track.headings[0]))
        self._car = CarModel(self._config.car, pose)
        self._rng = np.random.default_rng(self._config.image.seed)
        self._index = 0
        self._progress_steps = 0

    def fps(self) -> float:
        return self._config.camera.fps

    def send(self, wheel_pct: float, speed_pct: float) -> None:
        self._car.command(wheel_pct, speed_pct)

    def stop(self) -> None:
        self.send(WHEEL_STRAIGHT, 0.0)

    def read(self) -> tuple[float, np.ndarray]:
        self.advance()
        frame = self._camera.render(self._sheet, SHEET_PX_PER_CM, self._car.pose)
        return self._car.time_s, self._degrade(frame)

    def advance(self) -> None:
        """Move one frame forward without drawing it (for fast scoring)."""
        dt = 1.0 / self.fps() / PHYSICS_STEPS_PER_FRAME
        for _ in range(PHYSICS_STEPS_PER_FRAME):
            self._car.step(dt)
            self._update_progress()

    def ground_truth(self) -> SimState:
        offsets = [self._offset(corner) for corner in self._corners()]
        progress = self._progress_steps * self._track.step_cm
        return SimState(
            time_s=self._car.time_s, pose=self._car.pose, speed_cm_s=self._car.speed_cm_s,
            progress_cm=progress, lateral_offset_cm=self._offset(self._car.pose.position()),
            laps=max(0, self._progress_steps // len(self._track.centerline)),
            lane_exit=max(map(abs, offsets)) > self._track.lane_width_cm / 2)

    def top_view(self, px_per_cm: float = 7.0) -> np.ndarray:
        """Sheet from above with the car drawn on it, for people to look at."""
        view = cv2.resize(self._sheet, None, fx=px_per_cm / SHEET_PX_PER_CM,
                          fy=px_per_cm / SHEET_PX_PER_CM, interpolation=cv2.INTER_AREA)
        body = np.round(np.array(self._corners()) * px_per_cm).astype(np.int32)
        cv2.fillPoly(view, [body], (0, 190, 255))
        cv2.line(view, tuple(map(int, body[0])), tuple(map(int, body[1])), (200, 60, 0), 2)
        return view

    def _corners(self) -> list[np.ndarray]:
        """Front-left, front-right, rear-right, rear-left corners of the car body."""
        car, pose = self._config.car, self._car.pose
        overhang = (car.length_cm - car.wheelbase_cm) / 2
        half = car.width_cm / 2
        return [pose.position() + pose.forward() * along + pose.right() * side
                for along, side in ((car.wheelbase_cm + overhang, -half),
                                    (car.wheelbase_cm + overhang, half),
                                    (-overhang, half), (-overhang, -half))]

    def _nearby(self, point: np.ndarray) -> int:
        """Nearest center-line step, searched only around the car's own place, so a
        neighboring lane is never mistaken for the current one."""
        n = len(self._track.centerline)
        reach = round(PROGRESS_SEARCH_CM / self._track.step_cm)
        shifts = np.arange(-reach, reach + 1)
        points = self._track.centerline[(self._index + shifts) % n]
        return int(shifts[np.argmin(np.linalg.norm(points - point, axis=1))])

    def _update_progress(self) -> None:
        shift = self._nearby(self._car.pose.position())
        self._index = (self._index + shift) % len(self._track.centerline)
        self._progress_steps += shift

    def _offset(self, point: np.ndarray) -> float:
        """Signed distance from the center line, positive to the right."""
        i = (self._index + self._nearby(point)) % len(self._track.centerline)
        delta = point - self._track.centerline[i]
        heading = self._track.headings[i]
        side = -np.sin(heading) * delta[0] + np.cos(heading) * delta[1]
        return float(np.copysign(np.linalg.norm(delta), side))

    def _degrade(self, frame: np.ndarray) -> np.ndarray:
        image = self._config.image
        if image.blur_px > 1:
            kernel = image.blur_px | 1
            frame = cv2.GaussianBlur(frame, (kernel, kernel), 0)
        if image.brightness != 1.0:
            frame = cv2.convertScaleAbs(frame, alpha=image.brightness)
        if image.noise_std > 0:
            noise = self._rng.normal(0, image.noise_std, frame.shape[:2])[..., None]
            frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
        return frame
