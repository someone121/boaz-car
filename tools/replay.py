"""Run lane detection on a recorded car-camera video. Nothing is sent to the car.

    python -m tools.replay "media/original (3).mp4"

Writes runs/replay/<video name>.mp4 with the detection drawn on it. Yellow is the center
line found from dashes, orange is a guess from one solid line.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.control.lane_driver import load_driver_config
from src.core.config import load_config
from src.perception.lane import LaneDetector, LaneEstimate
from src.perception.overlay import draw_lane


def describe(estimate: LaneEstimate, min_confidence: float) -> str:
    if estimate.confidence >= min_confidence:
        return "dashes"
    if estimate.wall_path is not None and len(estimate.wall_path) >= 2:
        return "solid line"
    return "nothing"


def replay(video: str, out: Path, detector: LaneDetector, min_confidence: float) -> Counter:
    """Returns how many frames were solved by each method."""
    capture = cv2.VideoCapture(video)
    if not capture.isOpened():
        raise OSError(f"cannot open {video}")
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    counts: Counter = Counter()
    writer = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            estimate = detector.detect(frame)
            counts[describe(estimate, min_confidence)] += 1
            view = detector.view(frame)
            image = draw_lane(frame, estimate, view)
            flat = view.warp(frame)
            height = round(flat.shape[0] * 1.5)
            width = round(image.shape[1] * height / image.shape[0]) // 2 * 2
            flat = cv2.resize(flat, (flat.shape[1] * 3 // 2, height))
            joined = np.hstack([cv2.resize(image, (width, height)), flat])
            if writer is None:
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (joined.shape[1], joined.shape[0]))
                if not writer.isOpened():
                    raise OSError(f"cannot write {out}")
            writer.write(joined)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--config", default="configs/sim.yaml")
    parser.add_argument("--driver", default="configs/driver.yaml")
    args = parser.parse_args()
    driver = load_driver_config(args.driver)
    detector = LaneDetector(load_config(args.config).camera, driver.lane_width_cm)
    out = Path("runs/replay") / (Path(args.video).stem + ".mp4")
    counts = replay(args.video, out, detector, driver.min_confidence)
    total = sum(counts.values())
    if not total:
        raise SystemExit("the video has no readable frames")
    for method in ("dashes", "solid line", "nothing"):
        print(f"{method:11s}{100 * counts[method] / total:5.0f}% of frames")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
