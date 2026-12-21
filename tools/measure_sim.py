"""Run the same measurements on the simulated car that we will do on the real one.

    python -m tools.measure_sim

Compare the printed numbers with the real car, then correct configs/sim.yaml.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

from src.core.config import CarConfig, load_config
from src.core.types import WHEEL_STRAIGHT, Pose
from src.sim.car import CarModel
from src.sim.oracle import OracleDriver
from src.sim.simulator import Simulator
from src.sim.track import Track, load_track

DT = 0.005
SETTLE_S = 3.0
MAX_CIRCLE_CM = 10_000


@dataclass(frozen=True)
class LapScore:
    laps_per_minute: float
    max_offset_cm: float
    left_lane: bool


def _drive(car: CarModel, wheel: float, speed: float, seconds: float) -> None:
    for _ in range(round(seconds / DT)):
        car.command(wheel, speed)
        car.step(DT)


def turning_diameter_cm(config: CarConfig, wheel_pct: float, speed_pct: float = 30) -> float:
    """Circle driven by the middle of the rear axle."""
    car = CarModel(config, Pose(0, 0, 0))
    _drive(car, wheel_pct, speed_pct, SETTLE_S)
    heading, distance = car.pose.heading, 0.0
    while abs(car.pose.heading - heading) < 2 * math.pi:
        _drive(car, wheel_pct, speed_pct, DT)
        distance += car.speed_cm_s * DT
        if car.speed_cm_s == 0 or distance > MAX_CIRCLE_CM:
            return math.inf
    return distance / math.pi


def cruise_speed_cm_s(config: CarConfig, speed_pct: float) -> float:
    car = CarModel(config, Pose(0, 0, 0))
    _drive(car, WHEEL_STRAIGHT, speed_pct, SETTLE_S)
    return car.speed_cm_s


def stopping_distance_cm(config: CarConfig, speed_pct: float) -> float:
    """Distance from sending 'stop' until the car stands, command delay included."""
    car = CarModel(config, Pose(0, 0, 0))
    _drive(car, WHEEL_STRAIGHT, speed_pct, SETTLE_S)
    start = car.pose.position()
    _drive(car, WHEEL_STRAIGHT, 0, SETTLE_S)
    return math.dist(start, car.pose.position())


def score_laps(sim: Simulator, driver: OracleDriver, track: Track, seconds: float = 60) -> LapScore:
    sim.reset()
    worst, left_lane = 0.0, False
    for _ in range(round(seconds * sim.fps())):
        sim.send(*driver.decide(sim.ground_truth()))
        sim.advance()
        state = sim.ground_truth()
        worst = max(worst, abs(state.lateral_offset_cm))
        left_lane = left_lane or state.lane_exit
    laps = sim.ground_truth().progress_cm / track.length_cm
    return LapScore(laps * 60 / seconds, worst, left_lane)


def report(config_path: str, track: Track) -> None:
    config = load_config(config_path)
    car = config.car
    print(f"Track {track.name}: {track.length_cm:.0f} cm per lap, "
          f"lane {track.lane_width_cm:.1f} cm, tightest bend radius {track.min_radius_cm():.1f} cm")
    print(f"Full-lock circle: {turning_diameter_cm(car, 0):.1f} cm left, "
          f"{turning_diameter_cm(car, 100):.1f} cm right")
    print("\nSpeed %   cm/s   stopping distance (cm)")
    for pct in (10, 20, 30, 45, 60, 80, 100):
        print(f"{pct:7d} {cruise_speed_cm_s(car, pct):6.1f} {stopping_distance_cm(car, pct):8.1f}")
    print("\nCheating driver (knows the true line), 60 s per row:")
    print("Speed %   laps   max offset (cm)   stayed in lane")
    sim = Simulator(config, track)
    for pct in (20, 30, 45, 60, 80):
        score = score_laps(sim, OracleDriver(car, track, pct), track)
        print(f"{pct:7d} {score.laps_per_minute:6.1f} {score.max_offset_cm:12.1f} "
              f"{'NO' if score.left_lane else 'yes':>18}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the simulated car")
    parser.add_argument("--config", default="configs/sim.yaml")
    parser.add_argument("--track", default="tracks/pink_1.yaml")
    parser.add_argument("--reverse", action="store_true", help="drive the lap the other way")
    args = parser.parse_args()
    track = load_track(args.track)
    report(args.config, track.reversed() if args.reverse else track)


if __name__ == "__main__":
    main()
