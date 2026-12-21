"""Measure a sheet from one phone photo or video frame instead of using a ruler.

    python -m tools.measure_sheet photo.jpg --size 70 100
    python -m tools.measure_sheet video.mp4 --at 35 --size 70 100

Click the 4 sheet corners: top-left, top-right, bottom-right, bottom-left.
Saves the flattened sheet to runs/sheet.png. Works for dark lines on a light sheet.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PX_PER_CM = 10
MIN_CONTRAST = 38
DASH_LENGTH_CM = (0.8, 6.0)
MAX_DASH_WIDTH_CM = 1.4
LANE_WIDTH_CM = (6.0, 25.0)
MAX_OFF_CENTER = 1.6
Spread = tuple[float, float, float]


@dataclass(frozen=True)
class SheetStats:
    """Each spread is (10th percentile, median, 90th percentile)."""

    dashes: int
    lane_width_cm: Spread
    dash_length_cm: Spread
    dash_spacing_cm: Spread


def flatten(image: np.ndarray, corners: np.ndarray, size_cm: tuple[float, float]) -> np.ndarray:
    w, h = (round(v * PX_PER_CM) for v in size_cm)
    target = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    matrix = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), target)
    return cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_CUBIC)


def measure(sheet: np.ndarray) -> SheetStats:
    gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
    background = cv2.medianBlur(gray, 6 * PX_PER_CM + 1)
    ink = (cv2.subtract(background, gray) > MIN_CONTRAST).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    found = [dash for i in range(1, count)
             if (dash := _read_dash(labels, i, stats[i])) is not None]
    if len(found) < 5:
        raise ValueError("found fewer than 5 center dashes: check the corners and the lighting")
    centers = np.array([center for center, _, _ in found])
    distance = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    np.fill_diagonal(distance, np.inf)
    return SheetStats(len(found), _spread([lane for _, _, lane in found]),
                      _spread([length for _, length, _ in found]), _spread(distance.min(1)))


def _read_dash(labels: np.ndarray, index: int,
               stat: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """(center, length, lane width) in cm, or None if this blob is not a center dash."""
    x, y, w, h = stat[:4]
    ys, xs = np.nonzero(labels[y:y + h, x:x + w] == index)
    points = np.column_stack([xs + x, ys + y]).astype(np.float32)
    center, sides, _ = cv2.minAreaRect(points)
    length, width = max(sides) / PX_PER_CM, min(sides) / PX_PER_CM
    if not (DASH_LENGTH_CM[0] < length < DASH_LENGTH_CM[1]
            and width < min(MAX_DASH_WIDTH_CM, length / 2)):
        return None
    direction = np.linalg.eigh(np.cov(points.T))[1][:, 1]
    lane = _lane_width(labels, index, np.array(center), direction)
    return None if lane is None else (np.array(center) / PX_PER_CM, length, lane)


def _lane_width(labels: np.ndarray, own: int, center: np.ndarray,
                direction: np.ndarray) -> float | None:
    """Look sideways from a dash for the line on each side."""
    sideways = np.array([-direction[1], direction[0]])
    left = _distance_to_line(labels, own, center, -sideways)
    right = _distance_to_line(labels, own, center, sideways)
    if left is None or right is None or max(left, right) > MAX_OFF_CENTER * min(left, right):
        return None
    total = left + right
    return total if LANE_WIDTH_CM[0] < total < LANE_WIDTH_CM[1] else None


def _distance_to_line(labels: np.ndarray, own: int, start: np.ndarray,
                      direction: np.ndarray) -> float | None:
    for step in range(1, round(LANE_WIDTH_CM[1] * PX_PER_CM)):
        x, y = np.round(start + step * direction).astype(int)
        if not (0 <= y < labels.shape[0] and 0 <= x < labels.shape[1]):
            return None
        if labels[y, x] not in (0, own):
            return step / PX_PER_CM
    return None


def _spread(values) -> Spread:
    low, middle, high = np.percentile(values, [10, 50, 90])
    return float(low), float(middle), float(high)


def load_image(path: str, at_s: float) -> np.ndarray:
    if Path(path).suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
        capture = cv2.VideoCapture(path)
        capture.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000)
        ok, image = capture.read()
        capture.release()
        image = image if ok else None
    else:
        data = np.fromfile(path, np.uint8)  # imread cannot open Hebrew paths on Windows
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise OSError(f"cannot read an image from {path}")
    return image


def click_corners(image: np.ndarray) -> np.ndarray:
    scale = min(1.0, 900 / image.shape[0])
    view, points = cv2.resize(image, None, fx=scale, fy=scale), []

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            cv2.circle(view, (x, y), 5, (0, 255, 0), -1)

    window = "Click: top-left, top-right, bottom-right, bottom-left (Esc cancels)"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    while len(points) < 4:
        cv2.imshow(window, view)
        if cv2.waitKey(20) == 27:
            raise SystemExit("cancelled")
    cv2.destroyAllWindows()
    return np.array(points, np.float32) / scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--size", type=float, nargs=2, required=True, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--at", type=float, default=0.0, help="time in the video, seconds")
    parser.add_argument("--corners", type=float, nargs=8, help="x y of the 4 corners, no clicking")
    parser.add_argument("--out", default="runs/sheet.png")
    args = parser.parse_args()
    image = load_image(args.image, args.at)
    corners = np.array(args.corners).reshape(4, 2) if args.corners else click_corners(image)
    sheet = flatten(image, corners, tuple(args.size))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", sheet)[1].tofile(args.out)
    stats = measure(sheet)
    print(f"{stats.dashes} center dashes found. Values in cm: low / typical / high")
    for label, values in (("Lane width", stats.lane_width_cm),
                          ("Dash length", stats.dash_length_cm),
                          ("Dash to dash", stats.dash_spacing_cm)):
        print(f"  {label:13s}" + " / ".join(f"{v:.1f}" for v in values))


if __name__ == "__main__":
    main()
