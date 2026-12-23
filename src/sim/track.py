"""Track geometry, random variations, and the top-down picture the camera looks at."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.core.config import build_section

SAMPLE_STEP_CM = 0.25
MIN_SHEET_MARGIN_CM = 0.3
CURVATURE_WINDOW_CM = 1.5

# BGR colors sampled from the recordings.
THEMES: dict[str, dict] = {
    "pink": {"surface": (150, 100, 208), "line": (35, 22, 28), "edges": True},
    "white": {"surface": (205, 208, 210), "line": (30, 28, 28), "edges": True},
    "grey": {"surface": (62, 52, 48), "line": (225, 225, 225), "edges": False},
}


class InvalidTrackError(ValueError):
    """The lane leaves the sheet or touches itself."""


@dataclass(frozen=True)
class Track:
    name: str
    theme: str
    size_cm: tuple[float, float]
    lane_width_cm: float
    line_width_cm: float
    dash_length_cm: tuple[float, float]
    dash_gap_cm: tuple[float, float]
    seed: int
    waypoints_cm: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        for key in ("size_cm", "dash_length_cm", "dash_gap_cm"):
            pair = tuple(getattr(self, key))
            if len(pair) != 2 or min(pair) <= 0:
                raise ValueError(f"{key} must be two positive numbers")
            object.__setattr__(self, key, pair)
        for key in ("dash_length_cm", "dash_gap_cm"):
            if getattr(self, key)[0] > getattr(self, key)[1]:
                raise ValueError(f"{key} must be [smallest, largest]")
        object.__setattr__(self, "waypoints_cm", tuple(tuple(p) for p in self.waypoints_cm))
        if any(len(p) != 2 for p in self.waypoints_cm):
            raise ValueError("each waypoint must be [x, y]")
        if self.theme not in THEMES:
            raise ValueError(f"unknown theme '{self.theme}', choose from {sorted(THEMES)}")
        if len(self.waypoints_cm) < 4:
            raise ValueError("a track needs at least 4 waypoints")
        if min(self.lane_width_cm, self.line_width_cm) <= 0:
            raise ValueError("track widths must be positive")

    @cached_property
    def centerline(self) -> np.ndarray:
        """Closed center line as evenly spaced (x, y) points, last point not repeated."""
        return _resample_closed(_catmull_rom_closed(np.array(self.waypoints_cm, float)),
                                SAMPLE_STEP_CM)

    @cached_property
    def step_cm(self) -> float:
        return float(np.linalg.norm(
            np.roll(self.centerline, -1, axis=0) - self.centerline, axis=1).mean())

    @property
    def length_cm(self) -> float:
        return self.step_cm * len(self.centerline)

    @cached_property
    def headings(self) -> np.ndarray:
        delta = np.roll(self.centerline, -1, axis=0) - np.roll(self.centerline, 1, axis=0)
        return np.arctan2(delta[:, 1], delta[:, 0])

    def nearest_step(self, point: np.ndarray) -> int:
        """Index of the center-line point closest to a place on the sheet."""
        return int(np.linalg.norm(self.centerline - point, axis=1).argmin())

    def place(self, along_cm: float, right_cm: float) -> tuple[float, float]:
        """Point on the sheet, given the distance along the lap and to the right of the line."""
        i = round(along_cm / self.step_cm) % len(self.centerline)
        x, y = self.centerline[i]
        return (float(x - right_cm * np.sin(self.headings[i])),
                float(y + right_cm * np.cos(self.headings[i])))

    def reversed(self) -> Track:
        """The same sheet, driven the other way."""
        return replace(self, name=f"{self.name}_reversed", waypoints_cm=self.waypoints_cm[::-1])

    def min_radius_cm(self) -> float:
        """Tightest bend of the center line, averaged over a short window."""
        n = max(1, round(CURVATURE_WINDOW_CM / self.step_cm))
        turn = np.roll(self.headings, -n) - np.roll(self.headings, n)
        turn = np.abs((turn + np.pi) % (2 * np.pi) - np.pi)
        return float(2 * n * self.step_cm / max(turn.max(), 1e-9))

    def lane_mask(self, px_per_cm: float) -> np.ndarray:
        w, h = (round(v * px_per_cm) for v in self.size_cm)
        mask = np.zeros((h, w), np.uint8)
        cv2.polylines(mask, [_to_px(self.centerline, px_per_cm)], True, 255,
                      round(self.lane_width_cm * px_per_cm))
        return mask

    def validate(self) -> None:
        low = self.centerline.min(0) - self.lane_width_cm / 2
        high = self.centerline.max(0) + self.lane_width_cm / 2
        if (low < MIN_SHEET_MARGIN_CM).any() or \
                (high > np.array(self.size_cm) - MIN_SHEET_MARGIN_CM).any():
            raise InvalidTrackError("the lane leaves the sheet")
        # A clean loop is a ring: one outer outline and one hole. Lanes that
        # touch each other create extra holes.
        contours, _ = cv2.findContours(self.lane_mask(10), cv2.RETR_CCOMP,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) != 2:
            raise InvalidTrackError("two parts of the lane touch each other")

    def render(self, px_per_cm: float) -> np.ndarray:
        """Draw the sheet from above as a BGR image."""
        theme = THEMES[self.theme]
        w, h = (round(v * px_per_cm) for v in self.size_cm)
        image = np.full((h, w, 3), theme["surface"], np.uint8)
        thickness = max(1, round(self.line_width_cm * px_per_cm))
        if theme["edges"]:
            contours, _ = cv2.findContours(self.lane_mask(px_per_cm), cv2.RETR_CCOMP,
                                           cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(image, contours, -1, theme["line"], thickness)
        for dash in self.dashes():
            cv2.polylines(image, [_to_px(dash, px_per_cm)], False, theme["line"],
                          thickness, cv2.LINE_AA)
        return image

    def dashes(self) -> list[np.ndarray]:
        """Uneven dashes, like the hand-drawn ones. Same seed, same dashes."""
        rng = np.random.default_rng(self.seed)
        result, s = [], 0.0
        while True:
            length = rng.uniform(*self.dash_length_cm)
            if s + length + self.dash_gap_cm[0] > self.length_cm:
                return result
            first, last = round(s / self.step_cm), round((s + length) / self.step_cm)
            result.append(self.centerline[first:last + 1])
            s += length + rng.uniform(*self.dash_gap_cm)


def load_track(path: str | Path) -> Track:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    track = build_section(Track, str(path), raw)
    track.validate()
    return track


def random_variation(base: Track, seed: int, attempts: int = 200) -> Track:
    """A different valid sheet: moved bends, mirroring, color, width and dashes."""
    rng = np.random.default_rng(seed)
    size = np.array(base.size_cm)
    for _ in range(attempts):
        points = np.array(base.waypoints_cm) + rng.normal(0, 0.5, (len(base.waypoints_cm), 2))
        for axis in range(2):
            if rng.random() < 0.5:
                points[:, axis] = size[axis] - points[:, axis]
        if rng.random() < 0.5:
            points = points[::-1]
        dash, gap = rng.uniform(1.2, 3.0), rng.uniform(0.8, 2.5)
        candidate = replace(
            base, name=f"{base.name}_var{seed}", theme=str(rng.choice(["pink", "white"])),
            lane_width_cm=float(rng.uniform(9.5, base.lane_width_cm)),
            dash_length_cm=(dash, dash * 1.5), dash_gap_cm=(gap, gap * 2),
            seed=seed, waypoints_cm=tuple(map(tuple, points.tolist())))
        try:
            candidate.validate()
        except InvalidTrackError:
            continue
        return candidate
    raise InvalidTrackError(f"no valid variation found in {attempts} attempts")


def _to_px(points_cm: np.ndarray, px_per_cm: float) -> np.ndarray:
    return np.round(points_cm * px_per_cm).astype(np.int32).reshape(-1, 1, 2)


def _catmull_rom_closed(points: np.ndarray, per_segment: int = 40) -> np.ndarray:
    """Smooth closed curve through all points (centripetal, so it does not loop)."""
    n, curve = len(points), []
    for i in range(n):
        p = [points[(i + k) % n] for k in (-1, 0, 1, 2)]
        t = np.cumsum([0.0] + [max(np.linalg.norm(p[k + 1] - p[k]), 1e-9) ** 0.5
                               for k in range(3)])
        u = np.linspace(t[1], t[2], per_segment, endpoint=False)[:, None]

        def mix(a, b, ta, tb):
            return ((tb - u) * a + (u - ta) * b) / (tb - ta)

        a = [mix(p[k], p[k + 1], t[k], t[k + 1]) for k in range(3)]
        b = [mix(a[k], a[k + 1], t[k], t[k + 2]) for k in range(2)]
        curve.append(mix(b[0], b[1], t[1], t[2]))
    return np.vstack(curve)


def _resample_closed(points: np.ndarray, step: float) -> np.ndarray:
    closed = np.vstack([points, points[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    targets = np.linspace(0, s[-1], max(8, round(s[-1] / step)), endpoint=False)
    return np.column_stack([np.interp(targets, s, closed[:, k]) for k in range(2)])
