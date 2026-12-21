"""Steering toward a goal point."""
from __future__ import annotations

import math

from src.core.types import WHEEL_STRAIGHT


def wheel_toward(forward_cm: float, right_cm: float, wheelbase_cm: float,
                 max_left_deg: float, max_right_deg: float) -> float:
    """Wheel % that drives an arc through a point given relative to the rear axle."""
    distance_sq = forward_cm ** 2 + right_cm ** 2
    if distance_sq == 0:
        return WHEEL_STRAIGHT
    steer = math.atan(2 * wheelbase_cm * right_cm / distance_sq)
    limit = max_right_deg if steer > 0 else max_left_deg
    share = max(-1.0, min(1.0, steer / math.radians(limit)))
    return WHEEL_STRAIGHT * (1 + share)
