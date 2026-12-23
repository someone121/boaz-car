"""Finds obstacles in the camera picture by their color (FR-P1) and follows them (FR-P3)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.core.config import CameraConfig, build_section
from src.core.types import Pose
from src.perception.bev import BirdsEyeView

BIN_DEG = 0.5
MAX_BEARING_DEG = 75.0
SPECK_PX = 3  # thinner colored marks in the camera picture are ignored
EDGE_BINS = 4  # an obstacle that ends this close to the side of the picture may continue
# Along one obstacle the distance changes smoothly from ray to ray. A bigger step than this
# (at least so many cm, or this share of the distance) means another obstacle behind it.
JUMP_CM, JUMP_SHARE = 2.0, 0.2


@dataclass(frozen=True)
class DetectionConfig:
    hues: Mapping[str, float]
    hue_tolerance: float
    min_saturation: float
    min_value: float
    min_width_cm: float
    confirm_frames: int
    forget_frames: int
    match_cm: float

    def __post_init__(self) -> None:
        if not self.hues or self.hue_tolerance <= 0:
            raise ValueError("detection needs hues and a positive hue_tolerance")
        if any(not self.hue_tolerance <= hue <= 179 - self.hue_tolerance
               for hue in self.hues.values()):
            raise ValueError("detection hues, tolerance included, must be between 0 and 179")
        if min(self.min_width_cm, self.confirm_frames, self.forget_frames, self.match_cm) <= 0:
            raise ValueError("detection sizes and frame counts must be positive")


def load_detection_config(path: str | Path) -> DetectionConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return build_section(DetectionConfig, "detection", raw.get("detection"))


@dataclass(frozen=True)
class Detection:
    """outline: where the visible side of the obstacle meets the floor.

    Points are (forward, right) in cm from the rear axle.
    """

    kind: str
    outline: np.ndarray
    box: tuple[int, int, int, int]  # left, top, right, bottom in the camera picture
    cut: bool  # part of the base is outside the picture


@dataclass(frozen=True)
class TrackedObstacle:
    """The same, over several frames. outline is in the driver's own fixed coordinates."""

    number: int  # stays the same as long as it is followed
    kind: str
    outline: np.ndarray
    box: tuple[int, int, int, int] | None  # None while it is out of the picture
    hits: int
    misses: int
    confidence: float
    cut: bool


class ObstacleDetector:
    def __init__(self, config: DetectionConfig, camera: CameraConfig) -> None:
        self._config, self._camera_cm = config, camera.forward_of_rear_axle_cm
        self._view: BirdsEyeView | None = None

    def detect(self, frame: np.ndarray, view: BirdsEyeView) -> tuple[list[Detection], np.ndarray]:
        """Return the obstacles, and a mask of the flat view's pixels that they cover."""
        if view is not self._view:
            self._prepare(view)
        c = self._config
        # Colors are sorted out in the camera picture, not in the flat one. Where two colors
        # meet they blend into a third, and only here is that edge always thin enough to drop.
        hsv = cv2.cvtColor(frame[view.first_row:], cv2.COLOR_BGR2HSV)
        found, covered = [], np.zeros(view.visible.shape, bool)
        picture = np.zeros(frame.shape[:2], bool)
        for kind, center in c.hues.items():
            low = (center - c.hue_tolerance, c.min_saturation, c.min_value)
            high = (center + c.hue_tolerance, 255, 255)
            mask = cv2.inRange(hsv, low, high)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((SPECK_PX, SPECK_PX), np.uint8))
            picture[view.first_row:] = mask > 0
            flat = view.warp_mask(picture)
            if flat.any():  # the spot may be outside the flat view
                covered |= flat
                found.extend(replace(d, box=_up_to_the_top(frame, d.box, low, high))
                             for d in self._separate(kind, flat, view))
        return found, covered

    def _prepare(self, view: BirdsEyeView) -> None:
        """For every pixel of the flat view: which ray from the camera it is on, and how far."""
        rows, columns = view.visible.shape
        column, row = np.meshgrid(np.arange(columns), np.arange(rows))
        floor = view.to_floor(np.column_stack([column.ravel(), row.ravel()]))
        ahead, right = floor[:, 0] - self._camera_cm, floor[:, 1]
        bearing = np.degrees(np.arctan2(right, ahead))
        self._bins = round(2 * MAX_BEARING_DEG / BIN_DEG)
        self._bin = ((bearing + MAX_BEARING_DEG) / BIN_DEG).astype(int).clip(0, self._bins - 1) \
            .reshape(rows, columns)
        self._range = np.hypot(ahead, right).reshape(rows, columns)
        self._start = self._nearest(view.visible)
        self._view = view

    def _nearest(self, mask: np.ndarray) -> np.ndarray:
        """Distance to the first marked pixel on each ray, infinite if there is none."""
        nearest = np.full(self._bins, np.inf)
        np.minimum.at(nearest, self._bin[mask], self._range[mask])
        return nearest

    def _separate(self, kind: str, mask: np.ndarray, view: BirdsEyeView) -> list[Detection]:
        nearest = self._nearest(mask)
        rays = np.nonzero(np.isfinite(nearest))[0]
        reach = nearest[rays]
        jump = np.abs(np.diff(reach)) > np.maximum(JUMP_CM, JUMP_SHARE * reach[1:])
        breaks = np.nonzero(jump | (np.diff(rays) > 1))[0] + 1
        detections = []
        for piece in np.split(np.arange(len(rays)), breaks):
            angle = np.radians((rays[piece] + 0.5) * BIN_DEG - MAX_BEARING_DEG)
            outline = np.column_stack([self._camera_cm + reach[piece] * np.cos(angle),
                                       reach[piece] * np.sin(angle)])
            if _width(outline) < self._config.min_width_cm:
                continue
            on_rays = (self._bin >= rays[piece[0]]) & (self._bin <= rays[piece[-1]])
            ys, xs = np.nonzero(mask & on_rays)
            pixels = view.to_frame(view.to_floor(np.column_stack([xs, ys])))
            box = (*np.floor(pixels.min(0)).astype(int), *np.ceil(pixels.max(0)).astype(int))
            first = max(0, rays[piece[0]] - EDGE_BINS)
            last = min(self._bins - 1, rays[piece[-1]] + EDGE_BINS)
            at_side = not np.isfinite(self._start[[first, last]]).all()
            below = (reach[piece] <= self._start[rays[piece]] + 0.3).any()
            detections.append(Detection(kind, outline, tuple(map(int, box)),
                                        bool(at_side or below)))
        return detections


class ObstacleTracker:
    """An obstacle counts only after several frames in a row.

    One that left the picture is kept until the car has passed it. One that should be in
    the picture but is not has been removed, and is forgotten.
    """

    BEHIND_CM = -8.0

    def __init__(self, config: DetectionConfig, camera: CameraConfig) -> None:
        self._config, self._camera_cm = config, camera.forward_of_rear_axle_cm
        self._tracks: list[TrackedObstacle] = []
        self._next_number = 1

    @property
    def confirmed(self) -> list[TrackedObstacle]:
        return [t for t in self._tracks if t.hits >= self._config.confirm_frames]

    def update(self, detections: list[Detection], pose: Pose, view: BirdsEyeView) -> None:
        left = list(detections)
        tracks = []
        for track in self._tracks:
            seen = self._match(track, left, pose)
            if seen is not None:
                left = [d for d in left if d is not seen]
                tracks.append(self._seen_again(track, seen, pose))
            elif (missed := self._missed(track, detections, pose, view)) is not None:
                tracks.append(missed)
        for new in left:
            tracks.append(TrackedObstacle(self._next_number, new.kind, pose.to_world(new.outline),
                                          new.box, 1, 0, self._confidence(1), new.cut))
            self._next_number += 1
        self._tracks = tracks

    def _match(self, track: TrackedObstacle, detections: list[Detection],
               pose: Pose) -> Detection | None:
        best, best_gap = None, self._config.match_cm
        for detection in detections:
            if detection.kind != track.kind:
                continue
            points = pose.to_world(detection.outline)
            gap = np.linalg.norm(points[:, None] - track.outline[None], axis=2).min()
            if gap < best_gap:
                best, best_gap = detection, gap
        return best

    def _seen_again(self, track: TrackedObstacle, seen: Detection, pose: Pose) -> TrackedObstacle:
        # A full view beats a partial one, even an older one. Of two partial views, the wider.
        keep = seen.cut and (not track.cut or _width(seen.outline) < _width(track.outline))
        hits = track.hits + 1
        return replace(track, outline=track.outline if keep else pose.to_world(seen.outline),
                       cut=track.cut if keep else seen.cut, box=seen.box, hits=hits, misses=0,
                       confidence=self._confidence(hits))

    def _missed(self, track: TrackedObstacle, detections: list[Detection], pose: Pose,
                view: BirdsEyeView) -> TrackedObstacle | None:
        local = pose.to_local(track.outline)
        if local[:, 0].max() < self.BEHIND_CM:
            return None
        if track.hits < self._config.confirm_frames:
            return None  # "In a row" means that one miss starts the count again.
        middle = local.mean(0)
        if not view.contains(middle) or self._is_hidden(middle, detections):
            return replace(track, box=None)
        misses = track.misses + 1
        return None if misses >= self._config.forget_frames else \
            replace(track, box=None, misses=misses)

    def _is_hidden(self, point: np.ndarray, detections: list[Detection]) -> bool:
        """Another obstacle stands between the camera and this place."""
        camera = np.array([self._camera_cm, 0.0])
        bearing, distance = _polar(point[None] - camera)
        for detection in detections:
            bearings, distances = _polar(detection.outline - camera)
            if bearings.min() <= bearing[0] <= bearings.max() and distances.min() < distance[0]:
                return True
        return False

    def _confidence(self, hits: int) -> float:
        """Grows with every frame that agrees, and is 0.6 when the obstacle is confirmed."""
        return min(1.0, 0.6 * hits / self._config.confirm_frames)


def _up_to_the_top(frame: np.ndarray, box: tuple[int, int, int, int], low: tuple,
                   high: tuple) -> tuple[int, int, int, int]:
    """Extend a box over the part that rises above the floor area. Only for drawing."""
    left, top, right, bottom = box
    above = frame[:top + 1, max(0, left):right + 1]
    if above.size == 0:
        return box
    colored = cv2.inRange(cv2.cvtColor(above, cv2.COLOR_BGR2HSV), low, high).any(1)
    blank = np.nonzero(~colored[:-1])[0]
    return left, int(blank.max()) + 1 if len(blank) else 0, right, bottom


def _width(outline: np.ndarray) -> float:
    return float(np.linalg.norm(outline[-1] - outline[0]))


def _polar(steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.arctan2(steps[:, 1], steps[:, 0]), np.linalg.norm(steps, axis=1)
