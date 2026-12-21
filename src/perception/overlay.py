"""Draws what the detector found on top of the camera frame."""
from __future__ import annotations

import cv2
import numpy as np

from src.perception.bev import BirdsEyeView
from src.perception.lane import LaneEstimate

YELLOW, ORANGE, GREEN = (0, 255, 255), (0, 140, 255), (0, 220, 0)


def draw_lane(frame: np.ndarray, estimate: LaneEstimate, view: BirdsEyeView) -> np.ndarray:
    """Yellow: center line from dashes. Orange: guessed from a solid line. Green: dashes used."""
    image = frame.copy()
    thickness = max(2, frame.shape[1] // 250)
    if estimate.wall_path is not None and len(estimate.wall_path) >= 2:
        _line(image, view.to_frame(estimate.wall_path), ORANGE, thickness)
    if estimate.found:
        _line(image, view.to_frame(estimate.path), YELLOW, thickness)
    for dash in estimate.dashes:
        x, y = view.to_frame(dash.center[None])[0]
        cv2.circle(image, (round(float(x)), round(float(y))), 3 * thickness, GREEN, thickness)
    return image


def _line(image: np.ndarray, points: np.ndarray, color: tuple, thickness: int) -> None:
    cv2.polylines(image, [np.round(points).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
