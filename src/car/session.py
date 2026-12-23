"""The live driving loop: newest frame -> decide -> command -> show and save."""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from src.car.camera_stream import CameraStream, VideoLostError
from src.car.link import CarLink
from src.control.keyboard import apply_key, lower
from src.control.lane_driver import LaneDriver
from src.core.types import WHEEL_STRAIGHT
from src.perception.overlay import draw_lane, draw_obstacles
from src.recorder.run_recorder import RunRecorder, Telemetry

QUIT_KEYS = (ord("q"), 27)
STOP_KEY, GO_KEY = ord(" "), ord("g")
WHITE, RED = (255, 255, 255), (0, 0, 230)


class Window(Protocol):
    def show(self, image: np.ndarray) -> int:
        """Display the image and return the pressed key, or -1. Closing it counts as Q."""
        ...


class LiveWindow:
    def __init__(self, title: str) -> None:
        self._title = title
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)

    def show(self, image: np.ndarray) -> int:
        cv2.imshow(self._title, cv2.resize(image, (960, 540)))
        key = cv2.waitKey(1)
        closed = cv2.getWindowProperty(self._title, cv2.WND_PROP_VISIBLE) < 1
        return ord("q") if closed else key


def drive(stream: CameraStream, link: CarLink, window: Window, recorder: RunRecorder,
          make_driver: Callable[[], LaneDriver] | None) -> None:
    """Drive until Q. With make_driver the camera drives after G, otherwise the keyboard does.

    SPACE always stops. Lost video also stops, and G is needed again to continue.
    """
    driver = make_driver() if make_driver else None
    armed = False
    wheel, speed = WHEEL_STRAIGHT, 0.0
    picture = np.zeros((720, 1280, 3), np.uint8)
    while True:
        try:
            time_s, frame = stream.read()
        except VideoLostError:
            link.stop()
            armed, wheel, speed = False, WHEEL_STRAIGHT, 0.0
            picture = picture // 2
            _write(picture, "NO VIDEO - stopped", RED)
            if lower(window.show(picture)) in QUIT_KEYS:
                return
            continue

        telemetry = Telemetry(mode="manual")
        shown = frame
        if driver is not None:
            wheel, speed = driver.decide(time_s, frame)
            if not armed:
                wheel, speed = WHEEL_STRAIGHT, 0.0
            telemetry = describe(driver, frame, armed)
            shown = draw_lane(frame, driver.estimate, driver.view(frame))
            if driver.obstacles:
                draw_obstacles(shown, driver.obstacles, telemetry.behavior)
        speed = link.limit_speed(speed)
        link.send(wheel, speed)
        latency_ms = (time.monotonic() - time_s) * 1000
        picture = shown.copy()
        hint = "" if armed or driver is None else "  |  G to go"
        _write(picture, f"{telemetry.mode}  wheel {wheel:.0f}  speed {speed:.0f}  "
                        f"{latency_ms:.0f} ms{hint}", WHITE)
        if link.error:
            _write(picture, f"CANNOT REACH THE CAR: {link.error}", RED, line=2)
        recorder.add(time_s, frame, picture, wheel, speed,
                     Telemetry(**{**vars(telemetry), "latency_ms": latency_ms}))

        key = lower(window.show(picture))
        if key in QUIT_KEYS:
            return
        if key == STOP_KEY:
            armed, wheel, speed = False, WHEEL_STRAIGHT, 0.0
            link.stop()
        elif driver is None:
            wheel, speed = apply_key(key, wheel, speed)
        elif key == GO_KEY and not armed:
            driver, armed = make_driver(), True


def describe(driver: LaneDriver, frame: np.ndarray, armed: bool) -> Telemetry:
    estimate, goal, obstacle = driver.estimate, driver.goal, driver.nearest_obstacle
    path = estimate.path if estimate.found else estimate.wall_path
    offset = -float(path[0][1]) if path is not None and len(path) else None
    goal_x, curvature = None, 0.0
    if goal is not None:
        x = driver.view(frame).to_frame(goal[None])[0][0]
        goal_x = float(2 * x / frame.shape[1] - 1)
        curvature = float(2 * goal[1] / (goal @ goal))
    return Telemetry(goal_x, offset, estimate.visible_cm, curvature, estimate.confidence,
                     mode=driver.mode if armed else "stop",
                     obstacle_kind=obstacle.kind if obstacle else "",
                     obstacle_conf=obstacle.confidence if obstacle else None,
                     behavior=driver.behavior if armed else "stop")


def _write(image: np.ndarray, text: str, color: tuple[int, int, int], line: int = 1) -> None:
    place = (20, 45 * line)
    scale = image.shape[1] / 1280
    cv2.putText(image, text, place, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, text, place, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
