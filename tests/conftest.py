from dataclasses import replace
from pathlib import Path

import pytest

from src.core.config import load_config
from src.sim.track import load_track

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config():
    return load_config(ROOT / "configs" / "sim.yaml")


@pytest.fixture(scope="session")
def small_config(config):
    """Quarter resolution, no noise: fast and exact."""
    camera = replace(config.camera, width_px=320, height_px=180, fx_px=139, fy_px=139,
                     cx_px=160, cy_px=90)
    return replace(config, camera=camera, image=replace(config.image, noise_std=0, blur_px=0))


@pytest.fixture(scope="session")
def agile_config(small_config):
    """A car that turns tightly enough (about 16 cm circle) for the U-turns.

    The circle in configs/sim.yaml is too wide for them, see docs/simulator.md.
    """
    car = replace(small_config.car, max_steer_left_deg=27, max_steer_right_deg=27)
    return replace(small_config, car=car)


@pytest.fixture(scope="session")
def track():
    return load_track(ROOT / "tracks" / "pink_1.yaml")
