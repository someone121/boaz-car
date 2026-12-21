"""Stands in for the real car: receives the same UDP packets and films the simulated sheet."""
from __future__ import annotations

import socket
import time

import numpy as np

from src.car.link import CHECKSUM, EXTRA, NO_THROTTLE, PACKET, STEER, THROTTLE, LinkConfig
from src.core.types import WHEEL_STRAIGHT
from src.sim.simulator import Simulator


def decode_packet(config: LinkConfig, data: bytes) -> tuple[float, float] | None:
    """(wheel %, speed %), or None if the packet is damaged."""
    if len(data) != len(PACKET) or data[:STEER] != PACKET[:STEER] \
            or data[CHECKSUM] != data[STEER] ^ data[THROTTLE] ^ data[EXTRA]:
        return None
    center = config.steer_center_byte
    to_right = (data[STEER] - center) / (config.steer_right_byte - center)
    to_left = (data[STEER] - center) / (config.steer_left_byte - center)
    share = to_right if to_right > 0 else -to_left
    speed = (data[THROTTLE] - NO_THROTTLE) / (config.full_speed_byte - NO_THROTTLE)
    return WHEEL_STRAIGHT * (1 + share), 100 * speed


class FakeCar:
    """Runs in real time. Use it as the capture object of a CameraStream."""

    def __init__(self, sim: Simulator, config: LinkConfig) -> None:
        self.sim, self._config = sim, config
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind((config.ip, config.port))
        self._socket.setblocking(False)
        self._next_s = time.monotonic()
        self.packets = 0
        self.lane_exits = 0

    @property
    def address(self) -> tuple[str, int]:
        return self._socket.getsockname()

    def isOpened(self) -> bool:  # noqa: N802 (OpenCV naming)
        return self._socket.fileno() >= 0

    def read(self) -> tuple[bool, np.ndarray]:
        time.sleep(max(0.0, self._next_s - time.monotonic()))
        self._next_s = max(self._next_s + 1 / self.sim.fps(), time.monotonic())
        for command in self._receive():
            self.packets += 1
            self.sim.send(*command)
        frame = self.sim.read()[1]
        self.lane_exits += self.sim.ground_truth().lane_exit
        return True, frame

    def release(self) -> None:
        self._socket.close()

    def _receive(self) -> list[tuple[float, float]]:
        commands = []
        while True:
            try:
                command = decode_packet(self._config, self._socket.recv(64))
            except BlockingIOError:
                return commands
            if command is not None:
                commands.append(command)
