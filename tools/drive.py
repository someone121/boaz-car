"""Drive the simulated car with the keyboard, or watch a driver.

    python -m tools.drive                  drive by hand
    python -m tools.drive --camera         watch it drive by camera only
    python -m tools.drive --auto           watch the cheating driver (knows the true line)
    python -m tools.drive --variation 5    another random sheet
    python -m tools.drive --auto --record runs/demo.mp4 --seconds 20
    python -m tools.drive --camera --steer 27 --scenario scenarios/s08_slalom.json

Keys: A/D steer, C center, W/S faster/slower, SPACE stop, R restart, Q or Esc quit.
      1/2/3 put a tree/barrier/ramp on the road ahead, X removes all obstacles.
Click the window first and use an English keyboard layout.
"""
from __future__ import annotations

import argparse
import random
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.control.keyboard import apply_key, lower
from src.control.lane_driver import (LaneDriver, load_driver_config, load_obstacle_settings,
                                     with_speed)
from src.core.config import load_config
from src.core.types import WHEEL_STRAIGHT
from src.editor.obstacle_factory import create_obstacle
from src.editor.scenario import load_scenario
from src.perception.overlay import draw_lane, draw_obstacles
from src.sim.oracle import OracleDriver
from src.sim.simulator import PlacementError, Simulator
from src.sim.track import Track, load_track, random_variation

WINDOW = "SketchDrive simulator"
# (time, frame) -> (wheel %, speed %, frame to show)
Driver = Callable[[float, np.ndarray], tuple[float, float, np.ndarray]]
PANEL_HEIGHT = 560
OBSTACLE_KEYS = {ord("1"): "tree", ord("2"): "barrier", ord("3"): "ramp"}
AHEAD_CM, SIDE_CM = 40.0, 3.5


def compose(sim: Simulator, frame: np.ndarray, wheel: float, speed: float) -> np.ndarray:
    def fit(image: np.ndarray) -> np.ndarray:
        width = round(image.shape[1] * PANEL_HEIGHT / image.shape[0]) // 2 * 2
        return cv2.resize(image, (width, PANEL_HEIGHT), interpolation=cv2.INTER_AREA)

    view = np.hstack([fit(frame), fit(sim.top_view())])
    state = sim.ground_truth()
    text = (f"wheel {wheel:.0f}%  speed {speed:.0f}% ({state.speed_cm_s:.0f} cm/s)  "
            f"offset {state.lateral_offset_cm:+.1f} cm  laps {state.laps}  t {state.time_s:.1f}s")
    cv2.putText(view, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
    if state.lane_exit or state.collision:
        problem = "COLLISION" if state.collision else "OUT OF LANE"
        cv2.putText(view, problem, (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 220), 3, cv2.LINE_AA)
    return view


def camera_driver(driver: LaneDriver) -> Driver:
    def decide(time_s: float, frame: np.ndarray) -> tuple[float, float, np.ndarray]:
        wheel, speed = driver.decide(time_s, frame)
        shown = draw_lane(frame, driver.estimate, driver.view(frame))
        draw_obstacles(shown, driver.obstacles, driver.behavior)
        return wheel, speed, shown
    return decide


def cheating_driver(sim: Simulator, driver: OracleDriver) -> Driver:
    return lambda _, frame: (*driver.decide(sim.ground_truth()), frame)


def record(sim: Simulator, driver: Driver, path: str, seconds: float) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = None
    time_s, frame = sim.read()
    try:
        for _ in range(round(seconds * sim.fps())):
            wheel, speed, shown = driver(time_s, frame)
            view = compose(sim, shown, wheel, speed)
            sim.send(wheel, speed)
            time_s, frame = sim.read()
            if writer is None:
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), sim.fps(),
                                         (view.shape[1], view.shape[0]))
                if not writer.isOpened():
                    raise OSError(f"cannot write video to {path}")
            writer.write(view)
    finally:
        if writer is not None:
            writer.release()


def put_ahead(sim: Simulator, track: Track, kind: str, side: int) -> str:
    """Place an obstacle on the road in front of the car. side: -1 left, 1 right."""
    where = track.place(sim.ground_truth().progress_cm + AHEAD_CM, 0 if kind == "ramp"
                        else side * SIDE_CM)
    size = {"tree": (4, 4), "barrier": (4, 2), "ramp": (6, 4)}[kind]
    try:
        return f"added {sim.add_obstacle(create_obstacle(kind, *where, *size))}"
    except PlacementError as problem:
        return f"not added: {problem}"


def play(sim: Simulator, track: Track, make_driver: Callable[[], Driver] | None) -> None:
    driver = make_driver() if make_driver else None
    wheel, speed = WHEEL_STRAIGHT, 0.0
    time_s, frame = sim.read()
    while True:
        started = time.perf_counter()
        shown = frame
        if driver is not None:
            wheel, speed, shown = driver(time_s, frame)
        cv2.imshow(WINDOW, compose(sim, shown, wheel, speed))
        sim.send(wheel, speed)
        time_s, frame = sim.read()
        spent_ms = (time.perf_counter() - started) * 1000
        key = cv2.waitKey(max(1, round(1000 / sim.fps() - spent_ms))) & 0xFF
        key = lower(key)
        if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("r"):
            sim.reset()
            driver = make_driver() if make_driver else None
            wheel, speed = WHEEL_STRAIGHT, 0.0
            time_s, frame = sim.read()
        elif key in OBSTACLE_KEYS:
            print(put_ahead(sim, track, OBSTACLE_KEYS[key], random.choice((-1, 1))))
        elif key == ord("x"):
            sim.clear_obstacles()
        elif driver is None:
            wheel, speed = apply_key(key, wheel, speed)
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/sim.yaml")
    parser.add_argument("--track", default="tracks/pink_1.yaml")
    parser.add_argument("--variation", type=int, help="seed of a random sheet")
    parser.add_argument("--reverse", action="store_true", help="drive the lap the other way")
    who = parser.add_mutually_exclusive_group()
    who.add_argument("--camera", action="store_true", help="drive by camera only")
    who.add_argument("--auto", action="store_true", help="watch the cheating driver")
    parser.add_argument("--steer", type=float,
                        help="pretend the wheels turn this many degrees to each side")
    parser.add_argument("--speed", type=float, default=30.0, help="speed %% on straights")
    parser.add_argument("--scenario", help="JSON file with obstacles to put on the road")
    parser.add_argument("--record", help="save a video instead of opening a window")
    parser.add_argument("--seconds", type=float, default=20.0, help="length of the recording")
    args = parser.parse_args()
    if not 0 <= args.speed <= 100:
        parser.error("--speed must be between 0 and 100")
    if args.steer is not None and not 0 < args.steer < 80:
        parser.error("--steer must be between 0 and 80 degrees")
    if args.record and not (args.auto or args.camera):
        parser.error("--record needs --camera or --auto")

    config, track = load_config(args.config), load_track(args.track)
    if args.variation is not None:
        track = random_variation(track, args.variation)
    if args.reverse:
        track = track.reversed()
    if args.steer is not None:
        config = replace(config, car=replace(config.car, max_steer_left_deg=args.steer,
                                             max_steer_right_deg=args.steer))
    sim = Simulator(config, track)
    for obstacle in load_scenario(args.scenario).obstacles if args.scenario else ():
        sim.add_obstacle(obstacle)
    settings = with_speed(load_driver_config("configs/driver.yaml"), args.speed, config.car)

    def make_driver() -> Driver:
        if args.camera:
            return camera_driver(LaneDriver(settings, config.car, config.camera,
                                            load_obstacle_settings("configs/driver.yaml")))
        return cheating_driver(sim, OracleDriver(config.car, track, args.speed))

    if args.record:
        record(sim, make_driver(), args.record, args.seconds)
    else:
        play(sim, track, make_driver if args.camera or args.auto else None)


if __name__ == "__main__":
    main()
