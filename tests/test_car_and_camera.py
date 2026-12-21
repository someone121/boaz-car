import math
from dataclasses import replace

import numpy as np
import pytest

from src.control.pure_pursuit import wheel_toward
from src.core.types import Pose
from src.sim.camera import GroundCamera
from src.sim.car import CarModel
from tools.measure_sim import cruise_speed_cm_s, stopping_distance_cm, turning_diameter_cm


def test_full_lock_circle_matches_the_measured_one(config):
    assert turning_diameter_cm(config.car, 0) == pytest.approx(31, rel=0.01)
    assert turning_diameter_cm(config.car, 100) == pytest.approx(26, rel=0.01)


def test_cruise_speed_follows_command(config):
    assert cruise_speed_cm_s(config.car, 60) == pytest.approx(
        0.6 * config.car.max_speed_cm_s, rel=0.01)
    assert cruise_speed_cm_s(config.car, 5) == 0


def test_stopping_distance_matches_formula(config):
    car = config.car
    expected = 0.6 * car.max_speed_cm_s * (car.command_latency_s + car.speed_time_constant_s)
    assert stopping_distance_cm(car, 60) == pytest.approx(expected, rel=0.05)


def test_above_50_turns_right(config):
    car = CarModel(config.car, Pose(0, 0, 0))
    for _ in range(50):
        car.command(80, 50)
        car.step(0.01)
    assert car.pose.y > 0
    assert car.pose.heading > 0


def test_command_waits_for_latency(config):
    car = CarModel(config.car, Pose(0, 0, 0))
    car.command(50, 100)
    car.step(config.car.command_latency_s - 0.01)
    assert car.speed_cm_s == 0
    car.step(0.02)
    assert car.speed_cm_s > 0


def test_watchdog_stops_car_when_commands_stop(config):
    car = CarModel(config.car, Pose(0, 0, 0))
    car.command(50, 100)
    for _ in range(300):
        car.step(0.01)
    assert car.speed_cm_s < 0.1


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_invalid_command_is_rejected(config, bad):
    with pytest.raises(ValueError, match="finite"):
        CarModel(config.car, Pose(0, 0, 0)).command(bad, 10)


def test_camera_geometry_matches_pinhole_math(config):
    camera_config = replace(config.camera, pitch_down_deg=0.0, distortion=(0, 0, 0, 0, 0))
    camera = GroundCamera(camera_config)
    row, column = 560, 840
    forward = camera_config.fy_px * camera_config.height_cm / (row - camera_config.cy_px)
    right = forward * (column - camera_config.cx_px) / camera_config.fx_px
    assert camera.forward_cm[row, column] == pytest.approx(forward)
    assert camera.right_cm[row, column] == pytest.approx(right)
    assert not camera.sees_floor[:360].any()


def test_object_on_the_right_appears_on_the_right(config):
    sheet = np.full((400, 400, 3), 255, np.uint8)
    sheet[220:240, 250:300] = 0  # ahead of and to the right of a car facing +x
    frame = GroundCamera(config.camera).render(sheet, 10, Pose(20, 20, 0))
    _, columns = np.nonzero(frame.max(axis=2) < 30)
    assert len(columns) > 0
    assert columns.min() > config.camera.cx_px


def test_pure_pursuit_direction_and_limits():
    assert wheel_toward(10, 0, 4, 35, 35) == 50
    assert wheel_toward(10, 2, 4, 35, 35) > 50
    assert wheel_toward(10, -2, 4, 35, 35) < 50
    assert wheel_toward(0.5, 3, 4, 35, 35) == 100
    assert wheel_toward(0, 0, 4, 35, 35) == 50
