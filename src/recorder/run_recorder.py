"""Saves a run: both videos, the Ex4 command file, and telemetry that explains it."""
from __future__ import annotations

import csv
import queue
import shutil
import threading
from dataclasses import astuple, dataclass, fields
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

QUEUE_FRAMES = 30


@dataclass(frozen=True)
class Telemetry:
    goal_x: float | None = None       # goal point in the picture: -1 left edge, 1 right edge
    lane_offset: float | None = None  # cm the car is right of the center line
    d_vis_cm: float = 0.0
    curvature: float = 0.0            # 1/cm, positive to the right
    confidence: float = 0.0
    latency_ms: float = 0.0           # from frame arrival to command sent
    mode: str = "stop"
    obstacle_kind: str = ""           # the nearest one being followed
    obstacle_conf: float | None = None
    behavior: str = ""


class RunRecorder:
    """Writes from its own thread, so the disk never delays driving.

    If the disk cannot keep up, whole frames are dropped (videos and tables together)
    and `dropped` counts them. Every file has one row or picture per saved frame.
    """

    def __init__(self, folder: Path, fps: float, config_files: tuple[str, ...] = ()) -> None:
        folder.mkdir(parents=True)
        for file in config_files:
            shutil.copy(file, folder)
        self.folder, self._fps = folder, fps
        self.dropped = 0
        self.error: str | None = None
        self._start_s: float | None = None
        self._count = 0
        self._jobs: queue.Queue = queue.Queue(QUEUE_FRAMES)
        self._thread = threading.Thread(target=self._write_all, name="recorder", daemon=True)
        self._thread.start()

    def __enter__(self) -> RunRecorder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def add(self, time_s: float, frame: np.ndarray, shown: np.ndarray, wheel: float,
            speed: float, telemetry: Telemetry) -> None:
        if self._start_s is None:
            self._start_s = time_s
        job = (time_s - self._start_s, self._count, frame, shown, wheel, speed, telemetry)
        try:
            self._jobs.put_nowait(job)
            self._count += 1
        except queue.Full:
            self.dropped += 1

    def close(self) -> None:
        self._jobs.put(None)
        self._thread.join()

    def _write_all(self) -> None:
        writers: list[cv2.VideoWriter] = []
        try:
            with open(self.folder / "commands.csv", "w", newline="") as commands_file, \
                    open(self.folder / "telemetry.csv", "w", newline="") as telemetry_file:
                commands, telemetry = csv.writer(commands_file), csv.writer(telemetry_file)
                commands.writerow(["time", "frame", "wheel", "speed"])
                telemetry.writerow(["time", "frame", *(f.name for f in fields(Telemetry))])
                while (job := self._jobs.get()) is not None:
                    time_s, index, frame, shown, wheel, speed, extra = job
                    if not writers:
                        writers.append(self._open("raw.mp4", frame))
                        writers.append(self._open("overlay.mp4", shown))
                    writers[0].write(frame)
                    writers[1].write(shown)
                    stamp = [f"{time_s:.3f}", index]
                    commands.writerow([*stamp, round(wheel), round(speed)])
                    telemetry.writerow([*stamp, *(_tidy(v) for v in astuple(extra))])
        except Exception as problem:  # noqa: BLE001 - reported at the end, must not stop driving
            self.error = str(problem)
            while self._jobs.get() is not None:
                pass
        finally:
            for writer in writers:
                writer.release()

    def _open(self, name: str, image: np.ndarray) -> cv2.VideoWriter:
        writer = cv2.VideoWriter(str(self.folder / name), cv2.VideoWriter_fourcc(*"mp4v"),
                                 self._fps, (image.shape[1], image.shape[0]))
        if not writer.isOpened():
            raise OSError(f"cannot write {self.folder / name}")
        return writer


def new_run_folder(root: str | Path = "runs") -> Path:
    return Path(root) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]


def _tidy(value: object) -> object:
    if value is None:
        return ""
    return f"{value:.4g}" if isinstance(value, float) else value
