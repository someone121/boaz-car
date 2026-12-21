"""Find the lens settings from a chessboard filmed with the car's camera.

    python -m tools.calibrate_camera media/chessboard.mp4 --square 2.5

--board is the number of INNER corners (a board of 10x7 squares is 9 6).
Prints values to copy into the camera section of configs/sim.yaml.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np

MIN_VIEWS = 8
MAX_VIEWS = 30
MIN_MOVE_SHARE = 0.03
GOOD_ERROR_PX = 1.0


@dataclass(frozen=True)
class Calibration:
    error_px: float
    views: int
    size_px: tuple[int, int]
    matrix: np.ndarray
    distortion: np.ndarray


def video_frames(path: str, every_s: float = 0.3) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise OSError(f"cannot open {path}")
    stride = max(1, round((capture.get(cv2.CAP_PROP_FPS) or 25) * every_s))
    index = 0
    try:
        while capture.grab():
            if index % stride == 0:
                ok, frame = capture.retrieve()
                if ok:
                    yield frame
            index += 1
    finally:
        capture.release()


def find_views(frames: Iterable[np.ndarray],
               board: tuple[int, int]) -> tuple[list[np.ndarray], tuple[int, int]]:
    views: list[np.ndarray] = []
    size = (0, 0)
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCornersSB(gray, board)
        if not found:
            continue
        corners = corners.reshape(-1, 1, 2).astype(np.float32)
        # Near-identical views add no information.
        if all(np.abs(corners - old).mean() > MIN_MOVE_SHARE * size[0] for old in views):
            views.append(corners)
        if len(views) == MAX_VIEWS:
            break
    return views, size


def calibrate(frames: Iterable[np.ndarray], board: tuple[int, int],
              square_cm: float) -> Calibration:
    views, size = find_views(frames, board)
    if len(views) < MIN_VIEWS:
        raise ValueError(f"only {len(views)} different views of the board, need {MIN_VIEWS}: "
                         "film slower, and move the board to the corners and tilt it")
    grid = np.zeros((board[0] * board[1], 3), np.float32)
    grid[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square_cm
    error, matrix, distortion, _, _ = cv2.calibrateCamera(
        [grid] * len(views), views, size, None, None)
    return Calibration(float(error), len(views), size, matrix, distortion.ravel()[:5])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--board", type=int, nargs=2, default=(9, 6))
    parser.add_argument("--square", type=float, required=True, help="side of one square, cm")
    args = parser.parse_args()
    result = calibrate(video_frames(args.video), tuple(args.board), args.square)
    verdict = "good" if result.error_px < GOOD_ERROR_PX else "POOR, film it again"
    print(f"# {result.views} views, error {result.error_px:.2f} px ({verdict})")
    print(f"  width_px: {result.size_px[0]}\n  height_px: {result.size_px[1]}")
    for name, value in (("fx_px", result.matrix[0, 0]), ("fy_px", result.matrix[1, 1]),
                        ("cx_px", result.matrix[0, 2]), ("cy_px", result.matrix[1, 2])):
        print(f"  {name}: {value:.1f}")
    print("  distortion: [" + ", ".join(f"{v:.5f}" for v in result.distortion) + "]")


if __name__ == "__main__":
    main()
