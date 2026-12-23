"""First-person view of the sheet and the obstacles on it, including lens distortion."""
from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from src.core.config import CameraConfig
from src.core.obstacle import Color, Obstacle
from src.core.types import Pose

FLOOR_BGR = (128, 133, 130)
WALL_BGR = (196, 204, 204)
MAX_VIEW_CM = 400.0
NEAREST_DEPTH_CM = 0.3
SUBPIXEL_BITS = 4


class GroundCamera:
    """For every pixel, knows which floor point it sees relative to the car.

    This is computed once. Each frame only moves those points with the car and
    samples the sheet there, so distortion costs nothing extra.
    """

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        matrix = self._matrix = np.array([[config.fx_px, 0, config.cx_px],
                                          [0, config.fy_px, config.cy_px], [0, 0, 1]], float)
        u, v = np.meshgrid(np.arange(config.width_px, dtype=float),
                           np.arange(config.height_px, dtype=float))
        pixels = np.stack([u.ravel(), v.ravel()], axis=1)[:, None]
        rays = cv2.undistortPoints(pixels, matrix, np.array(config.distortion, float))
        right, down = rays.reshape(config.height_px, config.width_px, 2).transpose(2, 0, 1)
        # Slopes of the picture's edges. Faces are cut there, because lens distortion would
        # fold points far outside the picture back into it.
        self._edges = [(0, right.min(), 1), (0, right.max(), -1),
                       (1, down.min(), 1), (1, down.max(), -1)]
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
        # Plain floats keep the arrays in float32, which is twice as fast.
        maps = [(float(origin[k]) + self._forward * float(forward[k])
                 + self._right * float(right[k])) * px_per_cm for k in range(2)]
        frame = cv2.remap(sheet, maps[0], maps[1], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=FLOOR_BGR)
        frame[~self.sees_floor] = WALL_BGR
        return frame

    def draw_obstacles(self, frame: np.ndarray, pose: Pose, obstacles: Iterable[Obstacle]) -> None:
        """Paint the obstacles over a rendered frame, the farthest faces first."""
        faces = _FaceList()
        for obstacle in obstacles:
            obstacle.render(faces)
        views = [(self._to_camera(corners, pose), color) for corners, color in faces.items]
        views.sort(key=lambda view: -np.linalg.norm(view[0].mean(0)))
        for corners, color in views:
            corners = _clip(corners, corners[:, 2] - NEAREST_DEPTH_CM)
            for axis, slope, sign in self._edges:
                corners = _clip(corners, sign * (corners[:, axis] - slope * corners[:, 2]))
            if len(corners) < 3:
                continue
            pixels, _ = cv2.projectPoints(corners, np.zeros(3), np.zeros(3), self._matrix,
                                          np.array(self._config.distortion))
            cv2.fillConvexPoly(frame, np.round(pixels * 2 ** SUBPIXEL_BITS).astype(np.int32),
                               color, cv2.LINE_AA, SUBPIXEL_BITS)

    def _to_camera(self, corners: np.ndarray, pose: Pose) -> np.ndarray:
        """World (x, y, height) -> camera (right, down, depth)."""
        step = corners[:, :2] - pose.position()
        ahead = step @ pose.forward() - self._config.forward_of_rear_axle_cm
        below = self._config.height_cm - corners[:, 2]
        pitch = np.radians(self._config.pitch_down_deg)
        return np.column_stack([step @ pose.right(),
                                below * np.cos(pitch) - ahead * np.sin(pitch),
                                ahead * np.cos(pitch) + below * np.sin(pitch)])


class _FaceList:
    """A Canvas that only collects the faces, so they can be sorted by distance."""

    def __init__(self) -> None:
        self.items: list[tuple[np.ndarray, Color]] = []

    def face(self, corners: np.ndarray, color: Color) -> None:
        self.items.append((corners, color))


def _clip(corners: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Keep the part of a face where `inside`, given per corner, is not negative."""
    kept = []
    for a, b, at_a, at_b in zip(corners, np.roll(corners, -1, axis=0), inside, np.roll(inside, -1)):
        if at_a >= 0:
            kept.append(a)
        if (at_a >= 0) != (at_b >= 0):
            kept.append(a + (b - a) * at_a / (at_a - at_b))
    return np.array(kept).reshape(-1, 3)
