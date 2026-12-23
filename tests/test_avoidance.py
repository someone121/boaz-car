"""Seeing obstacles in the picture, and planning a way around them."""
from dataclasses import replace

import numpy as np
import pytest

from src.control.lane_driver import LaneDriver, load_driver_config, load_obstacle_settings
from src.core.types import Pose
from src.editor.obstacle_factory import create_obstacle
from src.perception.lane import LaneDetector
from src.perception.obstacles import ObstacleDetector, ObstacleTracker, TrackedObstacle
from src.planning.planner import Planner
from src.sim.obstacles import BLUE
from src.sim.simulator import Simulator
from tests.conftest import ROOT
from tools.benchmark import Score, benchmark_config, report, score
from tools.drive import put_ahead

DRIVER = ROOT / "configs" / "driver.yaml"
HERE = Pose(0, 0, 0)
STRAIGHT = np.column_stack([np.arange(-6, 36, 1.0), np.zeros(42)])


@pytest.fixture(scope="module")
def half():
    return benchmark_config(27)


@pytest.fixture(scope="module")
def settings():
    return load_obstacle_settings(DRIVER)


def on_road(track, kind, along, right, w=4.0, h=2.0):
    return create_obstacle(kind, *track.place(along, right), w, h)


def look(half, settings, track, *obstacles):
    """What the detector reports from the start line."""
    sim = Simulator(half, track)
    for obstacle in obstacles:
        sim.add_obstacle(obstacle)
    frame = sim.read()[1]
    view = LaneDetector(half.camera, 12.0).view(frame)
    return ObstacleDetector(settings.detection, half.camera).detect(frame, view), view


# --- Perception ---

@pytest.mark.parametrize("theme", ["pink", "white", "grey"])
def test_empty_road_has_no_obstacles(half, settings, track, theme):
    (found, covered), _ = look(half, settings, replace(track, theme=theme))
    assert found == []
    assert not covered.any()


@pytest.mark.parametrize("theme", ["pink", "white", "grey"])
@pytest.mark.parametrize("kind, along, right", [("tree", 28, 3), ("barrier", 26, -3),
                                                ("ramp", 30, 0)])
def test_kind_and_place_are_measured(half, settings, track, theme, kind, along, right):
    track = replace(track, theme=theme)
    (found, covered), _ = look(half, settings, track, on_road(track, kind, along, right))
    assert [d.kind for d in found] == [kind]
    outline = found[0].outline
    # At 30 cm one row of the picture covers 0.8 cm of road, so allow two rows.
    assert outline[:, 0].min() == pytest.approx(along - 1, abs=1.6)
    assert outline[:, 1].min() == pytest.approx(right - 2, abs=0.8)
    assert outline[:, 1].max() == pytest.approx(right + 2, abs=0.8)
    assert not found[0].cut
    left, top, right_px, bottom = found[0].box
    assert 0 <= left < right_px < 640 and 0 <= top < bottom < 360
    taller_than_the_lens = kind != "ramp"
    assert (top < half.camera.cy_px) == taller_than_the_lens
    assert covered.any()


def test_color_outside_the_flat_view_is_harmless(half, settings):
    view = LaneDetector(half.camera, 12.0).view(np.zeros((360, 640, 3), np.uint8))
    outside = np.ones((360, 640), bool)
    outside[view._row[view.visible], view._column[view.visible]] = False
    outside[:view.first_row] = False
    frame = np.full((360, 640, 3), 128, np.uint8)
    frame[outside] = BLUE
    assert outside.any()
    assert ObstacleDetector(settings.detection, half.camera).detect(frame, view)[0] == []


def test_two_of_the_same_color_in_line_are_told_apart(half, settings, track):
    (found, _), _ = look(half, settings, track, on_road(track, "barrier", 24, -3),
                         on_road(track, "barrier", 33, 1))
    assert len(found) == 2


def test_obstacle_edges_are_not_taken_for_lane_lines(half, settings, track):
    sim = Simulator(half, track)
    sim.add_obstacle(on_road(track, "barrier", 28, 3.5))
    frame = sim.read()[1]
    lane = LaneDetector(half.camera, 12.0)
    flat = lane.view(frame).warp(frame)
    _, covered = ObstacleDetector(settings.detection, half.camera).detect(frame, lane.view(frame))
    estimate = lane.detect_flat(flat, covered)
    assert len(estimate.dashes) >= 2
    assert np.abs(estimate.path[:, 1]).max() < 1.0  # the road is straight here


def followed(half, settings, track, frames):
    """Feed the tracker True (obstacle in the picture) or False (empty road) frames."""
    (found, _), view = look(half, settings, track, on_road(track, "tree", 28, 0))
    tracker, counts = ObstacleTracker(settings.detection, half.camera), []
    for visible in frames:
        tracker.update(found if visible else [], HERE, view)
        counts.append(len(tracker.confirmed))
    return tracker, counts


def test_three_frames_in_a_row_are_needed(half, settings, track):
    assert followed(half, settings, track, [1, 1, 1])[1] == [0, 0, 1]
    assert followed(half, settings, track, [1, 1, 0, 1, 1])[1] == [0] * 5


def test_removed_obstacle_is_forgotten(half, settings, track):
    counts = followed(half, settings, track, [1] * 4 + [0] * 5)[1]
    assert counts[4] == 1  # one bad frame changes nothing
    assert counts[-1] == 0


def test_obstacle_beside_the_car_is_remembered_until_passed(half, settings, track):
    (found, _), view = look(half, settings, track, on_road(track, "tree", 28, 4))
    tracker = ObstacleTracker(settings.detection, half.camera)
    for _ in range(3):
        tracker.update(found, HERE, view)
    for forward in (25, 28, 31):
        tracker.update([], Pose(forward, 0, 0), view)
    assert len(tracker.confirmed) == 1
    assert tracker.confirmed[0].box is None
    tracker.update([], Pose(45, 0, 0), view)
    assert tracker.confirmed == []


# --- Planning ---

def seen(start, left, right, kind="tree", number=1):
    outline = np.column_stack([np.full(9, float(start)), np.linspace(left, right, 9)])
    return TrackedObstacle(number, kind, outline, None, 9, 0, 1.0, False)


def planned(settings, half, *obstacles, path=STRAIGHT, speed=11.0):
    planner = Planner(settings.avoidance, half.car, 12.0)
    return planner, planner.plan(path, HERE, speed, obstacles)


def side_at(plan, forward):
    return float(np.interp(forward, plan.path[:, 0], plan.path[:, 1]))


@pytest.mark.parametrize("left, right", [(1.0, 5.0), (-5.0, -1.0), (-1.0, 2.5)])
def test_path_leaves_room_and_returns(half, settings, left, right):
    planner, plan = planned(settings, half, seen(15, left, right),
                            path=np.column_stack([np.arange(-6, 50, 1.0), np.zeros(56)]))
    assert planner.behavior.name == "avoid"
    assert plan.speed_limit_pct == settings.avoidance.avoid_speed_pct
    car = half.car.width_cm / 2
    for forward in (11, 15, 18):  # from before the nose arrives until the end
        side = side_at(plan, forward)
        assert side + car < left or side - car > right
        assert abs(side) + car < 6
    assert side_at(plan, 45) == pytest.approx(0, abs=0.05)


def test_far_or_harmless_obstacle_changes_nothing(half, settings):
    for obstacle in (seen(15, 4, 6), seen(15, 8, 12)):  # at the edge; in the next lane
        planner, plan = planned(settings, half, obstacle)
        assert planner.behavior.name == "cruise"
        assert np.abs(plan.path[:, 1]).max() < 0.3
        assert plan.speed_limit_pct > 100


def test_gap_between_two_obstacles_is_used(half, settings):
    planner, plan = planned(settings, half, seen(15, -6, -1.5), seen(15, 3.5, 6, number=2))
    assert planner.behavior.name == "avoid"
    assert -1.5 + 1.6 < side_at(plan, 15) < 3.5 - 1.6


def test_middle_of_a_tight_gap_is_used(half, settings):
    # 4.4 cm between them: the car (3.2 cm) fits, but not with the full clearance.
    _, plan = planned(settings, half, seen(15, -6, -1), seen(15, 3.4, 6, number=2))
    assert side_at(plan, 15) == pytest.approx(1.2, abs=0.1)


def test_blocked_road_stops_the_car_only_when_close(half, settings):
    wall = seen(12, -6, 0), seen(13, 0, 6, number=2)
    planner, plan = planned(settings, half, *wall)
    assert planner.behavior.name == "stop"
    assert plan.speed_limit_pct == 0
    far = seen(24, -6, 0), seen(24, 0, 6, number=2)
    planner, plan = planned(settings, half, *far)
    assert planner.behavior.name == "avoid"
    assert plan.speed_limit_pct > 0


def test_passed_obstacle_does_not_block_the_road(half, settings):
    ahead = seen(12, 1, 5)
    planner, plan = planned(settings, half, seen(-6.5, -5, -1, number=2), ahead)
    assert planner.behavior.name == "avoid"
    assert plan.speed_limit_pct > 0


def test_stops_where_a_removed_obstacle_can_still_be_noticed(half, settings, track):
    careless = replace(settings, avoidance=replace(settings.avoidance, stop_gap_cm=0))
    sim, driver = Simulator(half, track), make_driver(half, careless)
    for right in (-3, 3):
        sim.add_obstacle(on_road(track, "barrier", 26, right, 6))
    time_s, frame = sim.read()
    moved = []
    for step in range(125):
        if step == 80:
            assert driver.behavior == "stop"
            sim.clear_obstacles()
        sim.send(*driver.decide(time_s, frame))
        time_s, frame = sim.read()
        moved.append(sim.ground_truth().progress_cm)
    assert moved[79] == pytest.approx(moved[75], abs=0.1)
    assert moved[-1] > moved[79] + 8


def test_ramp_is_crossed_slowly(half, settings):
    planner, plan = planned(settings, half, seen(15, -3, 3, kind="ramp"))
    assert planner.behavior.name == "slow_down"
    assert plan.speed_limit_pct == settings.avoidance.ramp_speed_pct
    assert np.abs(plan.path[:, 1]).max() < 0.01


def test_place_seen_from_afar_is_kept_when_close(half, settings):
    planner = Planner(settings.avoidance, half.car, 12.0)
    planner.plan(STRAIGHT, HERE, 11, [seen(20, 1, 5)])
    # Now it is beside the car and the guessed road is 3 cm off.
    wrong_road = STRAIGHT + [0, 3]
    plan = planner.plan(wrong_road, Pose(16, 0, 0), 11, [seen(20, 1, 5)])
    assert side_at(plan, 20) < 3 + 1 - 1.6


def test_front_corner_swing_is_allowed_for_in_bends(half, settings):
    angle = np.linspace(0, 1.6, 40)
    bend = np.column_stack([12 * np.sin(angle), 12 * (np.cos(angle) - 1)])  # to the left
    middle = np.array([12 * np.sin(0.9), 12 * (np.cos(0.9) - 1)])
    outward = np.array([np.sin(0.9), np.cos(0.9)])
    outline = middle + np.linspace(2.2, 5, 9)[:, None] * outward
    obstacle = replace(seen(0, 0, 1), outline=outline)
    _, plan = planned(settings, half, obstacle, path=bend)
    center = np.array([0, -12.0])
    nearest = np.linalg.norm(plan.path - middle, axis=1).argmin()
    front_corner = np.hypot(np.linalg.norm(plan.path[nearest] - center) + 1.6, 5.4)
    assert front_corner < 12 + 2.2


def test_bad_avoidance_settings_are_rejected(settings):
    with pytest.raises(ValueError, match="positive"):
        replace(settings.avoidance, approach_cm=0)
    with pytest.raises(ValueError, match="negative"):
        replace(settings.avoidance, stop_gap_cm=-1)
    with pytest.raises(ValueError, match="min_clearance"):
        replace(settings.avoidance, min_clearance_cm=2)
    with pytest.raises(ValueError, match="hue_tolerance"):
        replace(settings.detection, hue_tolerance=0)
    with pytest.raises(ValueError, match="positive"):
        replace(settings.detection, confirm_frames=0)


# --- The whole loop: camera pixels in, driving out ---

def make_driver(half, settings):
    return LaneDriver(load_driver_config(DRIVER), half.car, half.camera, settings)


def test_drives_around_a_tree_that_the_old_driver_hits(half, settings, track):
    tree = on_road(track, "tree", 34, 1.5, 4, 4)
    blind = score(half, track, LaneDriver(load_driver_config(DRIVER), half.car, half.camera),
                  [tree], 3.8)
    seeing = score(half, track, make_driver(half, settings), [tree], 5)
    assert blind.collisions == 1
    assert (seeing.collisions, seeing.lane_exits) == (0, 0)
    assert seeing.laps * track.length_cm > 44  # it went past


def test_stops_for_a_blocked_road_and_goes_on_when_cleared(half, settings, track):
    sim, driver = Simulator(half, track), make_driver(half, settings)
    for right in (-3, 3):
        sim.add_obstacle(on_road(track, "barrier", 32, right, 6))
    time_s, frame = sim.read()

    def drive(seconds):
        nonlocal time_s, frame
        for _ in range(round(25 * seconds)):
            sim.send(*driver.decide(time_s, frame))
            time_s, frame = sim.read()
            assert not sim.ground_truth().collision
        return sim.ground_truth()

    stopped = drive(4)
    assert driver.behavior == "stop"
    assert stopped.speed_cm_s < 0.1
    assert 12 < stopped.progress_cm < 25
    sim.clear_obstacles()
    assert drive(2).progress_cm > stopped.progress_cm + 10
    assert driver.behavior == "cruise"


def test_putting_obstacles_ahead_from_the_keyboard(small_config, track):
    sim = Simulator(small_config, track)
    assert put_ahead(sim, track, "tree", 1) == "added tree-1"
    assert put_ahead(sim, track, "ramp", 1) == "added ramp-2"


def test_benchmark_report():
    good, bad = Score(3, 0, 0, 1.0, 9.0, 1.0), Score(1.5, 2, 1, 2.0, 9.0, 4.0)
    text = report({("a.json", "A"): good, ("a.json", "B"): bad, ("a.json", "C1"): good,
                   ("b.json", "B"): bad, ("b.json", "C1"): bad})
    assert "1 of 2 scenarios" in text
    assert "75%" in text
