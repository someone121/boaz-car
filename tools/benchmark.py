"""Score the drivers on the saved obstacle scenarios (FR-T1).

    python -m tools.benchmark                          all scenarios, one minute each
    python -m tools.benchmark scenarios/s03.json       only this one
    python -m tools.benchmark --out docs/benchmark/first.md

A:  Exercise 4 driver, no obstacles
B:  Exercise 4 driver, with obstacles
C1: driver that sees obstacles by color, with obstacles
"""
from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from src.control.lane_driver import (LaneDriver, load_driver_config, load_obstacle_settings,
                                     with_speed)
from src.core.config import SimConfig, load_config
from src.core.obstacle import Obstacle
from src.editor.scenario import load_scenario
from src.sim.simulator import Simulator
from src.sim.track import Track, load_track

DRIVER_FILE = "configs/driver.yaml"
SETUPS = ("A", "B", "C1")
# cpu_count() counts each core twice on most laptops, and other programs need some too.
WORKERS = max(1, (os.cpu_count() or 2) // 2 - 1)


@dataclass(frozen=True)
class Score:
    laps: float
    collisions: int
    lane_exits: int
    wheel_change: float  # mean change of Wheel % between frames: lower is smoother
    frame_ms: float      # mean time to decide
    closest_cm: float    # largest distance from the center line


@dataclass(frozen=True)
class Job:
    scenario: str
    setup: str
    steer_deg: float
    speed_pct: float
    seconds: float


def benchmark_config(steer_deg: float) -> SimConfig:
    """Half resolution, which is faster, and wheels that turn enough for the U-turns."""
    config = load_config("configs/sim.yaml")
    c = config.camera
    camera = replace(c, width_px=c.width_px // 2, height_px=c.height_px // 2, fx_px=c.fx_px / 2,
                     fy_px=c.fy_px / 2, cx_px=c.cx_px / 2, cy_px=c.cy_px / 2)
    car = replace(config.car, max_steer_left_deg=steer_deg, max_steer_right_deg=steer_deg)
    return replace(config, camera=camera, car=car)


def score(config: SimConfig, track: Track, driver: LaneDriver, obstacles: Iterable[Obstacle],
          seconds: float) -> Score:
    sim = Simulator(config, track)
    for obstacle in obstacles:
        sim.add_obstacle(obstacle)
    wheels, spent, worst = [], [], 0.0
    collisions = exits = 0
    before = sim.ground_truth()
    time_s, frame = sim.read()
    for _ in range(round(seconds * sim.fps())):
        started = time.perf_counter()
        wheel, speed = driver.decide(time_s, frame)
        spent.append(time.perf_counter() - started)
        wheels.append(wheel)
        sim.send(wheel, speed)
        time_s, frame = sim.read()
        state = sim.ground_truth()
        collisions += state.collision and not before.collision
        exits += state.lane_exit and not before.lane_exit
        worst = max(worst, abs(state.lateral_offset_cm))
        before = state
    return Score(before.progress_cm / track.length_cm, collisions, exits,
                 float(np.abs(np.diff(wheels)).mean()), 1000 * float(np.mean(spent)), worst)


def run(job: Job) -> Score:
    config, track = benchmark_config(job.steer_deg), load_track("tracks/pink_1.yaml")
    settings = with_speed(load_driver_config(DRIVER_FILE), job.speed_pct, config.car)
    seeing = load_obstacle_settings(DRIVER_FILE) if job.setup == "C1" else None
    driver = LaneDriver(settings, config.car, config.camera, seeing)
    obstacles = () if job.setup == "A" else load_scenario(job.scenario).obstacles
    return score(config, track, driver, obstacles, job.seconds)


def run_all(scenarios: list[str], steer: float, speed: float,
            seconds: float) -> dict[tuple[str, str], Score]:
    # A has no obstacles, so it is the same run for every scenario.
    keys = [(scenarios[0], "A")] + [(s, setup) for s in scenarios for setup in SETUPS[1:]]
    jobs = [Job(scenario, setup, steer, speed, seconds) for scenario, setup in keys]
    # One core per worker: OpenCV's own threads would only compete with each other.
    with ProcessPoolExecutor(min(WORKERS, len(jobs)), initializer=cv2.setNumThreads,
                             initargs=(1,)) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        try:
            return {key: future.result() for key, future in zip(keys, futures)}
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def report(scores: dict[tuple[str, str], Score]) -> str:
    lines = ["| Scenario | Setup | Laps | Collisions | Lane exits | Wheel change | Frame ms |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for (scenario, setup), s in scores.items():
        name = "no obstacles" if setup == "A" else Path(scenario).stem
        lines.append(f"| {name} | {setup} | {s.laps:.2f} | {s.collisions} | {s.lane_exits} "
                     f"| {s.wheel_change:.1f} | {s.frame_ms:.1f} |")
    base = next(s for (_, setup), s in scores.items() if setup == "A")
    seeing = [s for (_, setup), s in scores.items() if setup == "C1"]
    clean = sum(s.collisions == 0 for s in seeing)
    share = np.mean([s.laps for s in seeing]) / max(base.laps, 1e-9)
    lines += ["", f"C1 without a collision: {clean} of {len(seeing)} scenarios (goal: 9 of 10).",
              f"C1 laps compared with A: {share:.0%} (goal: 70%).",
              f"C1 without a lane exit: {sum(s.lane_exits == 0 for s in seeing)} of {len(seeing)}."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenarios", nargs="*", help="default: everything in scenarios/")
    parser.add_argument("--steer", type=float, default=27.0, help="degrees the wheels turn")
    parser.add_argument("--speed", type=float, default=30.0, help="speed %% on straights")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--out", help="also save the table here")
    args = parser.parse_args()
    scenarios = args.scenarios or sorted(str(p) for p in Path("scenarios").glob("*.json"))
    if not scenarios:
        parser.error("no scenarios found")
    text = report(run_all(scenarios, args.steer, args.speed, args.seconds))
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            f"# Benchmark\n\nWheels turn {args.steer:.0f} degrees, speed {args.speed:.0f}%, "
            f"{args.seconds:.0f} seconds per run.\n\n{text}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
