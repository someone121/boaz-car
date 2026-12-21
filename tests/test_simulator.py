from pathlib import Path

import numpy as np
import pytest

from src.control.keyboard import apply_key
from src.core.config import load_config
from src.sim.oracle import OracleDriver
from src.sim.simulator import Simulator
from src.sim.track import random_variation
from tools.drive import cheating_driver, compose, record
from tools.measure_sim import score_laps

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "sim.yaml"


def run(sim, commands):
    frames = []
    for command in commands:
        sim.send(*command)
        frames.append(sim.read()[1])
    return frames


def test_same_commands_give_same_frames(config, track):
    commands = [(50 + i, 40) for i in range(8)]
    first = run(Simulator(config, track), commands)
    second = run(Simulator(config, track), commands)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_reset_repeats_the_run(config, track):
    sim = Simulator(config, track)
    first = run(sim, [(50, 40)] * 5)
    sim.reset()
    assert all(np.array_equal(a, b) for a, b in zip(first, run(sim, [(50, 40)] * 5)))


def test_frame_time_and_size(config, track):
    time_s, frame = Simulator(config, track).read()
    assert time_s == pytest.approx(1 / 25)
    assert frame.shape == (720, 1280, 3)
    assert frame.dtype == np.uint8


@pytest.mark.parametrize("reverse", [False, True])
def test_oracle_completes_laps_in_lane(agile_config, track, reverse):
    track = track.reversed() if reverse else track
    score = score_laps(Simulator(agile_config, track),
                       OracleDriver(agile_config.car, track, 30), track)
    assert score.laps_per_minute >= 2
    assert not score.left_lane


@pytest.mark.parametrize("seed", range(4))
def test_oracle_drives_variations(agile_config, track, seed):
    sheet = random_variation(track, seed)
    score = score_laps(Simulator(agile_config, sheet),
                       OracleDriver(agile_config.car, sheet, 30), sheet, seconds=40)
    assert score.laps_per_minute >= 1


def test_driving_straight_leaves_the_lane(small_config, track):
    sim = Simulator(small_config, track)
    exits = []
    for _ in range(125):
        sim.send(50, 60)
        sim.advance()
        exits.append(sim.ground_truth().lane_exit)
    assert not exits[0]
    assert exits[-1]


def test_offset_is_positive_to_the_right(small_config, track):
    sim = Simulator(small_config, track)
    for _ in range(20):
        sim.send(65, 40)
        sim.advance()
    assert sim.ground_truth().lateral_offset_cm > 0.2


def test_standing_still_makes_no_laps(small_config, track):
    sim = Simulator(small_config, track)
    for _ in range(50):
        sim.stop()
        sim.advance()
    assert sim.ground_truth().laps == 0
    assert sim.ground_truth().progress_cm == 0


def test_keyboard_control_and_view(small_config, track):
    assert apply_key(ord("d"), 50, 20) == (60, 20)
    assert apply_key(ord("D"), 50, 20) == (60, 20)
    assert apply_key(ord("w"), 50, 100) == (50, 100)
    assert apply_key(ord(" "), 70, 40) == (70, 0)
    sim = Simulator(small_config, track)
    assert compose(sim, sim.read()[1], 50, 0).shape[0] == 560


def test_recording_writes_a_video(small_config, track, tmp_path):
    path = tmp_path / "demo.mp4"
    sim = Simulator(small_config, track)
    driver = cheating_driver(sim, OracleDriver(small_config.car, track, 30))
    record(sim, driver, str(path), 0.4)
    assert path.stat().st_size > 1000


@pytest.mark.parametrize("old, new, message", [
    ("  length_cm: 6.8", "  lenght_cm: 6.8", "unknown keys"),
    ("  width_cm: 3.2", "  width_cm: -1", "positive"),
    ("noise_std: 3.0", "noise_std: -1", "negative"),
    ("[0.0, 0.0, 0.0, 0.0, 0.0]", "[0.0, 0.0]", "distortion"),
])
def test_bad_config_is_rejected(tmp_path, old, new, message):
    text = CONFIG.read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)
