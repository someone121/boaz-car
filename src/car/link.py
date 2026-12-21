"""Sends wheel and speed commands to the real car over UDP."""
from __future__ import annotations

import math
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.core.config import build_section
from src.core.types import WHEEL_STRAIGHT

# Format from the course starter code: byte 9 steering, 10 throttle, 14 = XOR of bytes 9-11.
PACKET = bytes.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEER, THROTTLE, EXTRA, CHECKSUM = 9, 10, 11, 14
NO_THROTTLE = 128
CLOSING_S = 0.5  # repeat the stop this long before disconnecting


@dataclass(frozen=True)
class LinkConfig:
    ip: str
    port: int
    video_url: str
    video_transport: str
    fps: float
    send_hz: float
    watchdog_s: float
    video_timeout_s: float
    steer_left_byte: int
    steer_center_byte: int
    steer_right_byte: int
    full_speed_byte: int
    max_speed_pct: float

    def __post_init__(self) -> None:
        if min(self.fps, self.send_hz, self.watchdog_s, self.video_timeout_s) <= 0:
            raise ValueError("link rates and timeouts must be positive")
        if self.video_transport not in ("tcp", "udp"):
            raise ValueError("link.video_transport must be tcp or udp")
        for name in ("steer_left_byte", "steer_center_byte", "steer_right_byte",
                     "full_speed_byte"):
            value = getattr(self, name)
            if not isinstance(value, int) or not 0 <= value <= 255:
                raise ValueError(f"link.{name} must be a whole number from 0 to 255")
        low, high = sorted((self.steer_left_byte, self.steer_right_byte))
        if not low < self.steer_center_byte < high:
            raise ValueError("link.steer_center_byte must be between the left and right bytes")
        if not 0 <= self.max_speed_pct <= 100:
            raise ValueError("link.max_speed_pct must be between 0 and 100")


def load_link_config(path: str | Path) -> LinkConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return build_section(LinkConfig, "link", raw.get("link"))


def build_packet(config: LinkConfig, wheel_pct: float, speed_pct: float) -> bytes:
    share = (wheel_pct - WHEEL_STRAIGHT) / WHEEL_STRAIGHT
    end = config.steer_right_byte if share > 0 else config.steer_left_byte
    packet = bytearray(PACKET)
    packet[STEER] = round(config.steer_center_byte + abs(share) * (end - config.steer_center_byte))
    packet[THROTTLE] = round(NO_THROTTLE
                             + speed_pct / 100 * (config.full_speed_byte - NO_THROTTLE))
    packet[CHECKSUM] = packet[STEER] ^ packet[THROTTLE] ^ packet[EXTRA]
    return bytes(packet)


class CarLink:
    """Repeats the latest command from its own thread, so one lost packet does not matter.

    If send() is not called for watchdog_s, it sends "stop" instead. Use it with `with`:
    leaving the block always stops the car.
    """

    def __init__(self, config: LinkConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._command = (WHEEL_STRAIGHT, 0.0)
        self._command_s = -math.inf
        self._silent = False
        self._closing = threading.Event()
        self.error: str | None = None
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._thread = threading.Thread(target=self._repeat, name="car-link", daemon=True)
        self._thread.start()

    def __enter__(self) -> CarLink:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def send(self, wheel_pct: float, speed_pct: float) -> None:
        if not (math.isfinite(wheel_pct) and math.isfinite(speed_pct)):
            raise ValueError("wheel and speed must be finite numbers")
        wheel = min(100.0, max(0.0, wheel_pct))
        with self._lock:
            self._command = wheel, self.limit_speed(speed_pct)
            self._command_s = time.monotonic()
            self._transmit(*self._command)

    def limit_speed(self, speed_pct: float) -> float:
        return min(self._config.max_speed_pct, max(0.0, speed_pct))

    def stop(self) -> None:
        self.send(WHEEL_STRAIGHT, 0.0)

    def go_silent(self, silent: bool) -> None:
        """Send nothing at all, to check that the car stops by itself when it loses us."""
        with self._lock:
            self._silent = silent

    def close(self) -> None:
        if self._closing.is_set():
            return
        self.go_silent(False)
        self.stop()
        try:
            time.sleep(CLOSING_S)  # the thread keeps repeating the stop, even after Ctrl+C here
        finally:
            self._closing.set()
            self._thread.join()
            self._socket.close()

    def _repeat(self) -> None:
        while not self._closing.wait(1 / self._config.send_hz):
            with self._lock:
                wheel, speed = self._command
                if time.monotonic() - self._command_s > self._config.watchdog_s:
                    speed = 0.0
                self._transmit(wheel, speed)

    def _transmit(self, wheel: float, speed: float) -> None:
        if self._silent:
            return
        try:
            self._socket.sendto(build_packet(self._config, wheel, speed),
                                (self._config.ip, self._config.port))
            self.error = None
        except OSError as problem:  # Wi-Fi dropped: keep trying, the window shows the error
            self.error = str(problem)
