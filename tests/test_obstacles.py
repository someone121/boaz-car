"""Obstacles in the simulated world: placing, looks, collisions, ramps and saved scenarios."""
import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.core.obstacle import Obstacle
from src.editor.obstacle_factory import KINDS, create_obstacle
from src.editor.scenario import load_scenario, save_scenario
from src.sim.obstacles import Barrier, Ramp, Tree
from src.sim.simulator import PlacementError, Simulator
from tests.conftest import ROOT


@pytest.fixture
def sim(small_config, track):
    return Simulator(small_config, track)


def on_road(track, kind, along, right=0.0, w=4.0, h=3.0):
    return create_obstacle(kind, *track.place(along, right), w, h)


def drive(sim, speed, frames, wheel=50):
    states = []
    for _ in range(frames):
        sim.send(wheel, speed)
        sim.advance()
        states.append(sim.ground_truth())
    return states


def test_factory_makes_every_kind():
    assert {kind: type(create_obstacle(kind, 1, 2, 3, 4)) for kind in KINDS} == \
        {"tree": Tree, "ramp": Ramp, "barrier": Barrier}
    with pytest.raises(ValueError, match="unknown obstacle"):
        create_obstacle("cow", 1, 2, 3, 4)


@pytest.mark.parametrize("size", [(0, 3), (3, -1), (float("nan"), 3), (3, float("inf"))])
def test_bad_sizes_are_rejected(size):
    with pytest.raises(ValueError):
        create_obstacle("tree", 1, 2, *size)


def test_footprint_turns_with_the_road():
    flat = replace(create_obstacle("barrier", 10, 20, 6, 2), heading=np.pi / 2)
    # Driving down the sheet, the width of the obstacle lies along x.
    assert np.ptp(flat.footprint(), axis=0) == pytest.approx([6, 2])
    assert flat.footprint().mean(0) == pytest.approx([10, 20])


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_new_obstacle_is_in_the_next_frame(small_config, track, kind):
    empty, sim = Simulator(small_config, track), Simulator(small_config, track)
    assert np.array_equal(empty.read()[1], sim.read()[1])
    obstacle_id = sim.add_obstacle(on_road(track, kind, 30))
    changed = np.abs(empty.read()[1].astype(int) - sim.read()[1]).max(2) > 40
    assert changed.sum() > 50
    rows = np.nonzero(changed)[0]
    assert rows.max() > small_config.camera.height_px / 2  # it stands on the floor
    sim.remove_obstacle(obstacle_id)
    assert np.array_equal(empty.read()[1], sim.read()[1])


def test_colors_differ_from_the_sheet_and_from_each_other(sim, track):
    hues = []
    for kind in KINDS:
        faces = []
        create_obstacle(kind, 0, 0, 4, 4).render(
            type("Faces", (), {"face": lambda self, corners, color: faces.append(color)})())
        pixels = cv2.cvtColor(np.uint8([faces]), cv2.COLOR_BGR2HSV)[0]
        assert np.ptp(pixels[:, 0].astype(int)) <= 2  # shading keeps the hue
        assert 70 <= pixels[0, 0] <= 150              # not pink, red, yellow or grass green
        hues.append(int(pixels[0, 0]))
    assert min(np.diff(sorted(hues))) >= 18


def test_near_faces_hide_far_ones(sim, track):
    sim.add_obstacle(on_road(track, "tree", 60, w=3))
    sim.add_obstacle(on_road(track, "barrier", 26, w=6))
    frame = sim.read()[1]
    camera = sim.config.camera
    middle = frame[round(camera.cy_px) + 5, round(camera.cx_px)]
    assert middle[0] > 150 and middle[1] < 80  # blue, although the tree is behind it


def test_obstacle_beside_the_lens_does_not_break_drawing(sim, track):
    sim.add_obstacle(on_road(track, "barrier", 24, right=-4, w=2, h=6))
    for _ in range(80):
        sim.send(50, 40)
        assert sim.read()[1].shape == (180, 320, 3)
    assert sim.ground_truth().progress_cm > 30


def test_lens_distortion_does_not_fold_hidden_obstacles_into_the_picture(small_config, track):
    camera = replace(small_config.camera, distortion=(-0.3, 0, 0, 0, 0))
    config = replace(small_config, camera=camera)
    empty, sim = Simulator(config, track), Simulator(config, track)
    beside = on_road(track, "barrier", 4, right=9, h=2)  # off the road, outside the picture
    sim.add_obstacle(beside)
    assert np.array_equal(empty.read()[1], sim.read()[1])


def test_ramp_removed_while_the_car_is_on_it(sim, track, monkeypatch):
    sim.add_obstacle(on_road(track, "ramp", 30))
    touches = Simulator._touches

    def removed_meanwhile(self, obstacle):
        hit = touches(self, obstacle)
        if hit:
            self.clear_obstacles()
        return hit

    monkeypatch.setattr(Simulator, "_touches", removed_meanwhile)
    drive(sim, 40, 75)
    assert sim.obstacles == {}


def test_top_view_shows_obstacles(sim, track):
    before = sim.top_view()
    sim.add_obstacle(on_road(track, "ramp", 40))
    assert (before != sim.top_view()).any()


@pytest.mark.parametrize("along, w, message", [
    (40, 6.5, "too wide"),        # more than half of the 12 cm lane
    (18, 4, "too close"),         # right in front of the car
    (0, 4, "too close"),          # on the car
    (309, 4, "too close"),        # touching its rear bumper
])
def test_placement_rules(sim, track, along, w, message):
    with pytest.raises(PlacementError, match=message):
        sim.add_obstacle(on_road(track, "tree", along, w=w))
    assert not sim.obstacles


def test_placement_follows_the_car(sim, track):
    drive(sim, 40, 60)
    ahead = sim.ground_truth().progress_cm
    with pytest.raises(PlacementError, match="too close"):
        sim.add_obstacle(on_road(track, "tree", ahead + 15))
    sim.add_obstacle(on_road(track, "tree", ahead + 40))
    sim.add_obstacle(on_road(track, "tree", 0))  # already behind


def test_off_road_obstacle_is_allowed_and_harmless(sim, track):
    # 9 cm to the outer side of the start is off the lane, although it is next to the car.
    sim.add_obstacle(on_road(track, "tree", 2, right=9, w=3))
    assert not any(s.collision for s in drive(sim, 30, 50))


def test_ids_remove_and_clear(sim, track):
    first = sim.add_obstacle(on_road(track, "tree", 40))
    second = sim.add_obstacle(on_road(track, "tree", 60))
    assert first != second
    sim.obstacles.clear()  # only a copy
    assert set(sim.obstacles) == {first, second}
    sim.remove_obstacle(first)
    with pytest.raises(KeyError):
        sim.remove_obstacle(first)
    sim.clear_obstacles()
    assert sim.obstacles == {}


@pytest.mark.parametrize("kind, collides", [("tree", True), ("barrier", True), ("ramp", False)])
def test_collision_is_reported(sim, track, kind, collides):
    sim.add_obstacle(on_road(track, kind, 30))
    states = drive(sim, 30, 75)
    assert states[-1].progress_cm > 30
    assert any(s.collision for s in states) == collides


def test_passing_beside_an_obstacle_is_not_a_collision(sim, track):
    sim.add_obstacle(on_road(track, "barrier", 30, right=4, w=3))
    assert not any(s.collision for s in drive(sim, 30, 75))


def test_ramp_costs_speed_only_when_taken_too_fast(small_config, track):
    def slowest(speed):
        sim = Simulator(small_config, track)
        sim.add_obstacle(on_road(track, "ramp", 45))
        states = [s.speed_cm_s for s in drive(sim, speed, 200) if 35 < s.progress_cm < 55]
        return min(states) / max(states)

    assert slowest(18) > 0.95
    assert slowest(45) < 0.5


def test_same_run_twice_with_obstacles(small_config, track):
    def run():
        sim = Simulator(small_config, track)
        sim.add_obstacle(on_road(track, "tree", 30))
        sim.send(50, 40)
        return [sim.read()[1] for _ in range(5)]

    assert all(np.array_equal(a, b) for a, b in zip(run(), run()))


def test_scenario_round_trip(tmp_path, track):
    obstacles = [on_road(track, "tree", 40, 3), on_road(track, "ramp", 90, 0, 6, 4)]
    save_scenario(tmp_path / "new" / "a.json", "two things", obstacles)
    loaded = load_scenario(tmp_path / "new" / "a.json")
    assert loaded.name == "two things"
    for before, after in zip(obstacles, loaded.obstacles, strict=True):
        assert type(before) is type(after)
        assert (after.x, after.y, after.w, after.h) == \
            pytest.approx((before.x, before.y, before.w, before.h), abs=0.01)


@pytest.mark.parametrize("content, message", [
    ([], "expected an object"),
    ({"obstacles": [{"type": "tree", "x": 1}]}, "needs exactly"),
    ({"obstacles": [{"type": "cow", "x": 1, "y": 1, "w": 1, "h": 1}]}, "unknown obstacle"),
    ({"obstacles": [{"type": "tree", "x": "a", "y": 1, "w": 1, "h": 1}]}, "obstacle 0"),
])
def test_bad_scenarios_are_explained(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_scenario(path)


def test_saved_scenarios_follow_the_rules(small_config, track):
    files = sorted((ROOT / "scenarios").glob("*.json"))
    assert len(files) == 10
    for file in files:
        obstacles = load_scenario(file).obstacles
        assert 1 <= len(obstacles) <= 5
        sim = Simulator(small_config, track)
        for obstacle in obstacles:
            sim.add_obstacle(obstacle)


def test_a_new_kind_needs_only_a_class(sim, track):
    class Rock(Tree):
        kind = "rock"

    assert issubclass(Rock, Obstacle)
    assert sim.add_obstacle(Rock(*track.place(40, 0), 3, 3)).startswith("rock")
