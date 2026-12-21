"""Drive the simulated car with the keyboard, or watch a driver.

    python -m tools.drive                  drive by hand
    python -m tools.drive --camera         watch it drive by camera only
    python -m tools.drive --auto           watch the cheating driver (knows the true line)
    python -m tools.drive --variation 5    another random sheet
    python -m tools.drive --auto --record runs/demo.mp4 --seconds 20

Keys: A/D steer, C center, W/S faster/slower, SPACE stop, R restart, Q or Esc quit.
Click the window first and use an English keyboard layout.
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.control.keyboard import apply_key, lower
from src.control.lane_driver import LaneDriver, load_driver_config, with_speed
from src.core.config import load_config
from src.core.types import WHEEL_STRAIGHT
from src.perception.overlay import draw_lane
from src.sim.oracle import OracleDriver
from src.sim.simulator import Simulator
from src.sim.track import load_track, random_variation

WINDOW = "SketchDrive simulator"
# (time, frame) -> (wheel %, speed %, frame to show)
Driver = Callable[[float, np.ndarray], tuple[float, float, np.ndarray]]
PANEL_HEIGHT = 560


def compose(sim: Simulator, frame: np.ndarray, wheel: float, speed: float) -> np.ndarray:
    def fit(image: np.ndarray) -> np.ndarray:
        width = round(image.shape[1] * PANEL_HEIGHT / image.shape[0]) // 2 * 2
        return cv2.resize(image, (width, PANEL_HEIGHT), interpolation=cv2.INTER_AREA)

    view = np.hstack([fit(frame), fit(sim.top_view())])
    state = sim.ground_truth()
    text = (f"wheel {wheel:.0f}%  speed {speed:.0f}% ({state.speed_cm_s:.0f} cm/s)  "
            f"offset {state.lateral_offset_cm:+.1f} cm  laps {state.laps}  t {state.time_s:.1f}s")
    cv2.putText(view, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
    if state.lane_exit:
        cv2.putText(view, "OUT OF LANE", (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 220), 3, cv2.LINE_AA)
    return view


def camera_driver(driver: LaneDriver) -> Driver:
    def decide(time_s: float, frame: np.ndarray) -> tuple[float, float, np.ndarray]:
        wheel, speed = driver.decide(time_s, frame)
        return wheel, speed, draw_lane(frame, driver.estimate, driver.view(frame))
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


def play(sim: Simulator, make_driver: Callable[[], Driver] | None) -> None:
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
    settings = with_speed(load_driver_config("configs/driver.yaml"), args.speed, config.car)

    def make_driver() -> Driver:
        if args.camera:
            return camera_driver(LaneDriver(settings, config.car, config.camera))
        return cheating_driver(sim, OracleDriver(config.car, track, args.speed))

    if args.record:
        record(sim, make_driver(), args.record, args.seconds)
    else:
        play(sim, make_driver if args.camera or args.auto else None)


if __name__ == "__main__":
    main()
