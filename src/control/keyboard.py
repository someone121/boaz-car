"""Keys for driving by hand: A/D steer, C center, W/S faster/slower, SPACE stop."""
from __future__ import annotations

from src.core.types import WHEEL_STRAIGHT

WHEEL_STEP, SPEED_STEP = 10.0, 5.0


def lower(key: int) -> int:
    """Letter keys should work with Caps Lock on."""
    return key + 32 if ord("A") <= key <= ord("Z") else key


def apply_key(key: int, wheel: float, speed: float) -> tuple[float, float]:
    changes = {ord("a"): (wheel - WHEEL_STEP, speed), ord("d"): (wheel + WHEEL_STEP, speed),
               ord("c"): (WHEEL_STRAIGHT, speed), ord("w"): (wheel, speed + SPEED_STEP),
               ord("s"): (wheel, speed - SPEED_STEP), ord(" "): (wheel, 0.0)}
    wheel, speed = changes.get(lower(key), (wheel, speed))
    return min(100.0, max(0.0, wheel)), min(100.0, max(0.0, speed))
