"""Simulator settings, loaded from YAML. Unknown or missing keys are errors."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CarConfig:
    length_cm: float
    width_cm: float
    wheelbase_cm: float
    max_steer_left_deg: float
    max_steer_right_deg: float
    steer_trim_deg: float
    max_speed_cm_s: float
    min_moving_speed_pct: float
    speed_time_constant_s: float
    steer_time_constant_s: float
    command_latency_s: float
    watchdog_s: float

    def __post_init__(self) -> None:
        for name in ("length_cm", "width_cm", "wheelbase_cm", "max_speed_cm_s",
                     "speed_time_constant_s", "steer_time_constant_s", "watchdog_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"car.{name} must be positive")
        for name in ("max_steer_left_deg", "max_steer_right_deg"):
            if not 0 < getattr(self, name) < 80:
                raise ValueError(f"car.{name} must be between 0 and 80")
        if not 0 <= self.min_moving_speed_pct < 100:
            raise ValueError("car.min_moving_speed_pct must be in [0, 100)")
        if self.command_latency_s < 0:
            raise ValueError("car.command_latency_s cannot be negative")


@dataclass(frozen=True)
class CameraConfig:
    width_px: int
    height_px: int
    fps: float
    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    distortion: tuple[float, ...]
    height_cm: float
    pitch_down_deg: float
    forward_of_rear_axle_cm: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "distortion", tuple(float(v) for v in self.distortion))
        if min(self.width_px, self.height_px) < 16:
            raise ValueError("camera resolution is too small")
        if min(self.fps, self.fx_px, self.fy_px, self.height_cm) <= 0:
            raise ValueError("camera fps, focal lengths and height must be positive")
        if len(self.distortion) not in (4, 5, 8, 12, 14):
            raise ValueError("camera.distortion needs 5 values: k1 k2 p1 p2 k3")


@dataclass(frozen=True)
class ImageConfig:
    noise_std: float
    blur_px: int
    brightness: float
    seed: int

    def __post_init__(self) -> None:
        if self.noise_std < 0 or self.blur_px < 0 or self.brightness <= 0:
            raise ValueError("image noise and blur cannot be negative, brightness must be positive")


@dataclass(frozen=True)
class PlacementConfig:
    """Rules for adding obstacles while the car drives (FR-E6)."""

    max_width_share: float
    min_gap_ahead_cm: float

    def __post_init__(self) -> None:
        if not 0 < self.max_width_share <= 1 or self.min_gap_ahead_cm < 0:
            raise ValueError("placement.max_width_share must be in (0, 1] and "
                             "placement.min_gap_ahead_cm cannot be negative")


@dataclass(frozen=True)
class SimConfig:
    car: CarConfig
    camera: CameraConfig
    image: ImageConfig
    placement: PlacementConfig


def build_section(cls: type, section: str, raw: Any) -> Any:
    if not isinstance(raw, dict):
        raise ValueError(f"section '{section}' is missing or is not a mapping")
    expected = {f.name for f in fields(cls)}
    unknown, missing = set(raw) - expected, expected - set(raw)
    if unknown or missing:
        raise ValueError(f"section '{section}': unknown keys {sorted(unknown)}, "
                         f"missing keys {sorted(missing)}")
    return cls(**raw)


def load_config(path: str | Path) -> SimConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return SimConfig(
        car=build_section(CarConfig, "car", raw.get("car")),
        camera=build_section(CameraConfig, "camera", raw.get("camera")),
        image=build_section(ImageConfig, "image", raw.get("image")),
        placement=build_section(PlacementConfig, "placement", raw.get("placement")),
    )
