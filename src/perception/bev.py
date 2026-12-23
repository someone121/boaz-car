"""Turns a camera frame into a flat, to-scale view of the floor ahead (bird's-eye view)."""
from __future__ import annotations

import cv2
import numpy as np

from src.core.config import CameraConfig

PX_PER_CM = 10
NEAR_CM, FAR_CM = 7.0, 38.0
HALF_WIDTH_CM = 24.0


class BirdsEyeView:
    """Floor points are (forward, right) in cm from the middle of the rear axle."""

    def __init__(self, camera: CameraConfig, frame_size: tuple[int, int]) -> None:
        scale = frame_size[0] / camera.width_px
        if abs(frame_size[1] / camera.height_px - scale) > 0.01 * scale:
            raise ValueError(f"frame {frame_size} does not have the camera's proportions "
                             f"{camera.width_px}x{camera.height_px}")
        matrix = np.array([[camera.fx_px * scale, 0, camera.cx_px * scale],
                           [0, camera.fy_px * scale, camera.cy_px * scale], [0, 0, 1]])
        rows = round((FAR_CM - NEAR_CM) * PX_PER_CM)
        columns = round(2 * HALF_WIDTH_CM * PX_PER_CM)
        column, row = np.meshgrid(np.arange(columns), np.arange(rows))
        floor = self.to_floor(np.stack([column.ravel(), row.ravel()], axis=1))
        ahead, right = floor[:, 0] - camera.forward_of_rear_axle_cm, floor[:, 1]
        pitch = np.radians(camera.pitch_down_deg)
        depth = ahead * np.cos(pitch) + camera.height_cm * np.sin(pitch)
        down = camera.height_cm * np.cos(pitch) - ahead * np.sin(pitch)
        pixels, _ = cv2.projectPoints(np.column_stack([right, down, depth]), np.zeros(3),
                                      np.zeros(3), matrix, np.array(camera.distortion))
        maps = pixels.reshape(rows, columns, 2).astype(np.float32)
        self._map_x, self._map_y = maps[..., 0], maps[..., 1]
        self.visible = ((self._map_x >= 0) & (self._map_x < frame_size[0] - 1)
                        & (self._map_y >= 0) & (self._map_y < frame_size[1] - 1))
        self._row = np.round(self._map_y).clip(0, frame_size[1] - 1).astype(int)
        self._column = np.round(self._map_x).clip(0, frame_size[0] - 1).astype(int)
        self.first_row = int(self._row[self.visible].min())

    def warp(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(frame, self._map_x, self._map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def warp_mask(self, mask: np.ndarray) -> np.ndarray:
        """Flatten a yes/no picture of the camera frame, without blending."""
        return mask[self._row, self._column] & self.visible

    @staticmethod
    def to_floor(pixels: np.ndarray) -> np.ndarray:
        """(column, row) in the flat view -> (forward, right) in cm."""
        pixels = np.asarray(pixels, float)
        return np.column_stack([FAR_CM - pixels[:, 1] / PX_PER_CM,
                                pixels[:, 0] / PX_PER_CM - HALF_WIDTH_CM])

    @staticmethod
    def to_pixels(floor: np.ndarray) -> np.ndarray:
        floor = np.asarray(floor, float)
        return np.column_stack([(floor[:, 1] + HALF_WIDTH_CM) * PX_PER_CM,
                                (FAR_CM - floor[:, 0]) * PX_PER_CM])

    def nearest_cm(self) -> float:
        """The closest road straight ahead that is in the picture."""
        middle = self.visible.shape[1] // 2
        return float(self.to_floor([[middle, np.nonzero(self.visible[:, middle])[0].max()]])[0, 0])

    def contains(self, point: np.ndarray) -> bool:
        """Is this (forward, right) place in the picture?"""
        column, row = np.round(self.to_pixels(point[None])[0]).astype(int)
        rows, columns = self.visible.shape
        return 0 <= row < rows and 0 <= column < columns and bool(self.visible[row, column])

    def to_frame(self, floor: np.ndarray) -> np.ndarray:
        """(forward, right) in cm -> (x, y) in the camera frame, for drawing."""
        pixels = np.round(self.to_pixels(floor)).astype(int)
        column = pixels[:, 0].clip(0, self._map_x.shape[1] - 1)
        row = pixels[:, 1].clip(0, self._map_x.shape[0] - 1)
        return np.column_stack([self._map_x[row, column], self._map_y[row, column]])
