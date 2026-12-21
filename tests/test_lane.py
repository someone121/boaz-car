from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.control.lane_driver import LaneDriver, load_driver_config
from src.core.types import Pose
from src.perception.bev import BirdsEyeView
from src.perception.lane import LaneDetector
from src.sim.camera import GroundCamera
from src.sim.simulator import Simulator
from src.sim.track import random_variation
from tests.conftest import ROOT
from tools.drive import camera_driver, record
from tools.replay import replay


@pytest.fixture(scope="module")
def half(config):
    """Half resolution and a car that turns tightly enough for the U-turns."""
    c = config.camera
    camera = replace(c, width_px=640, height_px=360, fx_px=c.fx_px / 2, fy_px=c.fy_px / 2,
                     cx_px=c.cx_px / 2, cy_px=c.cy_px / 2)
    car = replace(config.car, max_steer_left_deg=27, max_steer_right_deg=27)
    return replace(config, camera=camera, car=car)


@pytest.fixture(scope="module")
def settings():
    return load_driver_config(ROOT / "configs" / "driver.yaml")


def pose_on(track, index, side_cm=0.0):
    heading = track.headings[index]
    x, y = track.centerline[index] + side_cm * np.array([-np.sin(heading), np.cos(heading)])
    return Pose(float(x), float(y), float(heading))


def look(config, track, pose):
    frame = GroundCamera(config.camera).render(track.render(20), 20, pose)
    return LaneDetector(config.camera, 12.0).detect(frame)


def to_world(path, pose):
    return pose.position() + path[:, :1] * pose.forward() + path[:, 1:] * pose.right()


def test_floor_points_return_to_the_same_pixel(half):
    camera = replace(half.camera, distortion=(-0.1, 0.01, 0, 0, 0))
    floor_of = GroundCamera(camera)
    view = BirdsEyeView(camera, (camera.width_px, camera.height_px))
    row, column = 300, 400
    floor = np.array([[floor_of.forward_cm[row, column] + camera.forward_of_rear_axle_cm,
                       floor_of.right_cm[row, column]]])
    assert view.to_frame(floor)[0] == pytest.approx([column, row], abs=2)


def test_wrong_frame_shape_is_rejected(half):
    with pytest.raises(ValueError, match="proportions"):
        BirdsEyeView(half.camera, (640, 480))


@pytest.mark.parametrize("theme", ["pink", "white", "grey"])
@pytest.mark.parametrize("side_cm", [-2.0, 0.0, 2.0])
def test_path_lies_on_the_true_line(half, track, theme, side_cm):
    pose = pose_on(track, 10, side_cm)
    estimate = look(half, replace(track, theme=theme), pose)
    assert estimate.dark_lines == (theme != "grey")
    assert len(estimate.dashes) >= 2
    gaps = np.linalg.norm(to_world(estimate.path, pose)[:, None] - track.centerline[None], axis=2)
    assert gaps.min(1).max() < 0.6


def test_solid_line_gives_a_path_when_dashes_are_hidden(half, track):
    bare = replace(track, dash_length_cm=(0.01, 0.01), dash_gap_cm=(400, 400))
    pose = pose_on(track, 10)
    estimate = look(half, bare, pose)
    assert not estimate.found
    gaps = np.linalg.norm(to_world(estimate.wall_path, pose)[:, None] - track.centerline[None],
                          axis=2)
    assert np.median(gaps.min(1)) < 1.0


def test_empty_floor_gives_nothing_and_the_car_stops(half, settings):
    frame = np.full((360, 640, 3), 130, np.uint8)
    driver = LaneDriver(settings, half.car, half.camera)
    assert driver.decide(0.04, frame) == (50.0, 0.0)
    assert driver.mode == "stop"


def test_remembered_path_bridges_a_short_gap_then_stops(half, settings, track):
    frame = GroundCamera(half.camera).render(track.render(20), 20, pose_on(track, 10))
    blank = np.full_like(frame, 130)
    driver = LaneDriver(settings, half.car, half.camera)
    driver.decide(0.04, frame)
    assert driver.mode == "chain"
    assert driver.decide(0.08, blank)[1] > 0
    assert driver.mode == "memory"
    for k in range(3, 40):
        _, speed = driver.decide(0.04 * k, blank)
    assert speed == 0


@pytest.mark.parametrize("sheet", ["forward", "reversed", "variation"])
def test_camera_only_lap_stays_in_lane(half, settings, track, sheet):
    track = {"forward": track, "reversed": track.reversed(),
             "variation": random_variation(track, 1)}[sheet]
    sim = Simulator(half, track)
    driver = LaneDriver(settings, half.car, half.camera)
    time_s, frame = sim.read()
    while sim.ground_truth().progress_cm < 1.1 * track.length_cm:
        sim.send(*driver.decide(time_s, frame))
        time_s, frame = sim.read()
        assert not sim.ground_truth().lane_exit
        assert time_s < 40
    assert sim.ground_truth().laps == 1


def test_replay_reports_what_was_found(half, settings, track, tmp_path):
    source, out = tmp_path / "source.mp4", tmp_path / "out" / "result.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360))
    frame = GroundCamera(half.camera).render(track.render(20), 20, pose_on(track, 10))
    for image in (frame, frame, np.full_like(frame, 130)):
        writer.write(image)
    writer.release()
    counts = replay(str(source), out, LaneDetector(half.camera, 12.0), settings.min_confidence)
    assert counts["dashes"] >= 2
    assert sum(counts.values()) == 3
    assert out.stat().st_size > 1000


def test_recording_with_the_camera_driver(half, settings, track, tmp_path):
    path = tmp_path / "camera.mp4"
    record(Simulator(half, track), camera_driver(LaneDriver(settings, half.car, half.camera)),
           str(path), 0.3)
    assert path.stat().st_size > 1000


def test_bad_driver_settings_are_rejected(settings):
    with pytest.raises(ValueError, match="positive"):
        replace(settings, lookahead_cm=0)
    with pytest.raises(ValueError, match="corner_speed"):
        replace(settings, corner_speed_pct=90)
