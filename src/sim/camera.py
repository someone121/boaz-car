"""First-person view of a flat sheet, including lens distortion."""
from __future__ import annotations

import cv2
import numpy as np

from src.core.config import CameraConfig
from src.core.types import Pose

FLOOR_BGR = (128, 133, 130)
WALL_BGR = (196, 204, 204)
MAX_VIEW_CM = 400.0


class GroundCamera:
    """For every pixel, knows which floor point it sees relative to the car.

    This is computed once. Each frame only moves those points with the car and
    samples the sheet there, so distortion costs nothing extra.
    """

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        matrix = np.array([[config.fx_px, 0, config.cx_px],
                           [0, config.fy_px, config.cy_px], [0, 0, 1]], float)
        u, v = np.meshgrid(np.arange(config.width_px, dtype=float),
                           np.arange(config.height_px, dtype=float))
        pixels = np.stack([u.ravel(), v.ravel()], axis=1)[:, None]
        rays = cv2.undistortPoints(pixels, matrix, np.array(config.distortion, float))
        right, down = rays.reshape(config.height_px, config.width_px, 2).transpose(2, 0, 1)
        pitch = np.radians(config.pitch_down_deg)
        ahead = np.cos(pitch) - down * np.sin(pitch)
        drop = np.sin(pitch) + down * np.cos(pitch)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(drop > 1e-6, config.height_cm / drop, np.inf)
            self.forward_cm = ahead * scale
            self.right_cm = right * scale
        self.sees_floor = (drop > 1e-6) & (ahead > 0) & (self.forward_cm < MAX_VIEW_CM)
        self._forward = np.where(self.sees_floor, self.forward_cm, 0).astype(np.float32)
        self._right = np.where(self.sees_floor, self.right_cm, 0).astype(np.float32)

    def render(self, sheet: np.ndarray, px_per_cm: float, pose: Pose) -> np.ndarray:
        forward, right = pose.forward(), pose.right()
        origin = pose.position() + forward * self._config.forward_of_rear_axle_cm
        maps = [((origin[k] + self._forward * float(forward[k]) + self._right * float(right[k]))
                 * px_per_cm).astype(np.float32) for k in range(2)]
        frame = cv2.remap(sheet, maps[0], maps[1], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=FLOOR_BGR)
        frame[~self.sees_floor] = WALL_BGR
        return frame
