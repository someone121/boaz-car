import csv
import ctypes
import socket
import sys
import time
from dataclasses import replace

import cv2
import numpy as np
import pytest

from src.car.camera_stream import CameraStream, VideoLostError, set_ffmpeg_option
from src.car.fake_car import decode_packet
from src.car.link import CarLink, build_packet, load_link_config
from src.car.session import drive
from src.control.lane_driver import LaneDriver, load_driver_config
from src.recorder.run_recorder import RunRecorder, Telemetry
from tests.conftest import ROOT
from tools.car import check, connect, find_motor_start, make_fake, measure_latency


@pytest.fixture(scope="module")
def config():
    return load_link_config(ROOT / "configs" / "real.yaml")


@pytest.fixture
def receiver():
    """Plays the car's UDP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(1.0)
        yield sock


def local(config, receiver):
    return replace(config, ip="127.0.0.1", port=receiver.getsockname()[1])


def collect(receiver, config, seconds):
    end, commands = time.monotonic() + seconds, []
    while time.monotonic() < end:
        commands.append(decode_packet(config, receiver.recv(64)))
    return commands


# Packets

def test_packets_match_the_course_starter_code(config):
    # Produced by build_packet(steering, throttle) in beginner_car_control.py.
    straight, gentle_forward = (0x80, 0x80), (0x80, 0x8A)
    for (steer, throttle), command in ((straight, (50, 0)), (gentle_forward, (50, 30)),
                                       ((0x40, 0x80), (0, 0)), ((0xC0, 0x80), (100, 0))):
        expected = bytearray.fromhex("ca47d5000000000066808080000080 99")
        expected[9], expected[10], expected[14] = steer, throttle, steer ^ throttle ^ 0x80
        assert build_packet(config, *command) == bytes(expected)


def test_damaged_packets_are_ignored(config):
    packet = bytearray(build_packet(config, 20, 30))
    assert decode_packet(config, bytes(packet)) == pytest.approx((20, 30), abs=2)
    packet[9] ^= 1
    assert decode_packet(config, bytes(packet)) is None
    assert decode_packet(config, b"short") is None


def test_swapped_bytes_reverse_the_directions(config):
    swapped = replace(config, steer_left_byte=192, steer_right_byte=64, full_speed_byte=96)
    packet = build_packet(swapped, 0, 100)
    assert (packet[9], packet[10]) == (192, 96)


@pytest.mark.parametrize("change", [{"steer_center_byte": 64}, {"full_speed_byte": 300},
                                    {"video_transport": "http"}, {"watchdog_s": 0},
                                    {"max_speed_pct": 120}])
def test_bad_link_settings_are_rejected(config, change):
    with pytest.raises(ValueError):
        replace(config, **change)


# Commands

def test_command_is_repeated_then_the_watchdog_stops_it(config, receiver):
    config = local(config, receiver)
    with CarLink(config) as link:
        link.send(80, 30)
        sent_s = time.monotonic()
        while decode_packet(config, receiver.recv(64))[1] > 0:
            pass
        assert time.monotonic() - sent_s < 0.25  # 0.2 s, plus slack for a busy computer
        link.send(80, 30)
        commands = collect(receiver, config, 0.6)
    speeds = [speed for _, speed in commands]
    assert speeds[0] == pytest.approx(30, abs=2)
    moving = sum(speed > 0 for speed in speeds)
    assert 3 <= moving <= 6
    assert not any(speeds[moving:])


def test_speed_is_capped(config, receiver):
    config = local(config, receiver)
    with CarLink(config) as link:
        link.send(50, 100)
        assert decode_packet(config, receiver.recv(64))[1] <= config.max_speed_pct + 2
        with pytest.raises(ValueError, match="finite"):
            link.send(float("nan"), 10)


def test_leaving_the_block_stops_the_car_even_after_a_crash(config, receiver):
    config = local(config, receiver)
    with pytest.raises(RuntimeError), CarLink(config) as link:
        link.send(80, 30)
        link.go_silent(True)
        raise RuntimeError("crash")
    receiver.setblocking(False)
    commands = []
    while True:
        try:
            commands.append(decode_packet(config, receiver.recv(64)))
        except BlockingIOError:
            break
    assert len(commands) >= 8
    assert commands[-7:] == [(50.0, 0.0)] * 7


def test_ctrl_c_while_closing_still_stops_the_car(config, receiver, monkeypatch):
    config = local(config, receiver)
    link = CarLink(config)
    link.send(80, 30)

    def interrupted(_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("src.car.link.time.sleep", interrupted)
        with pytest.raises(KeyboardInterrupt):
            link.close()
    receiver.setblocking(False)
    last = None
    while True:
        try:
            last = receiver.recv(64)
        except BlockingIOError:
            break
    assert decode_packet(config, last) == (50.0, 0.0)


def test_network_error_is_reported_and_does_not_crash(config):
    with CarLink(replace(config, ip="256.0.0.1")) as link:
        link.send(50, 10)
        assert link.error


# Video

class ScriptedCapture:
    def __init__(self, frames, pause_s=0.0):
        self.frames, self.pause_s = list(frames), pause_s

    def isOpened(self):  # noqa: N802
        return True

    def read(self):
        time.sleep(self.pause_s)
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        pass


def test_only_the_newest_frame_is_returned_once():
    frames = [np.full((4, 4, 3), k, np.uint8) for k in range(5)]
    with CameraStream(lambda: ScriptedCapture(frames), 25, 0.1) as stream:
        time.sleep(0.2)
        assert stream.read()[1][0, 0, 0] == 4
        with pytest.raises(VideoLostError):
            stream.read()


def test_video_reconnects():
    frame = np.zeros((4, 4, 3), np.uint8)
    with CameraStream(lambda: ScriptedCapture([frame]), 25, 0.1) as stream:
        stream.read()
        stream.read(timeout_s=2.0)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows keeps two environments")
def test_video_options_reach_the_ffmpeg_library():
    set_ffmpeg_option("OPENCV_TEST_OPTION", "udp")
    getenv = ctypes.cdll.msvcrt.getenv
    getenv.restype = ctypes.c_char_p
    assert getenv(b"OPENCV_TEST_OPTION") == b"udp"


# Recording

def test_run_files_have_one_row_per_frame(tmp_path):
    frame = np.zeros((90, 160, 3), np.uint8)
    with RunRecorder(tmp_path / "run", 25, (str(ROOT / "configs/real.yaml"),)) as recorder:
        for k in range(4):
            recorder.add(100 + k / 25, frame, frame, 52.4, 30, Telemetry(0.12, -1.8, mode="chain"))
    rows = list(csv.reader(open(tmp_path / "run" / "commands.csv")))
    assert rows[:3] == [["time", "frame", "wheel", "speed"], ["0.000", "0", "52", "30"],
                        ["0.040", "1", "52", "30"]]
    telemetry = list(csv.reader(open(tmp_path / "run" / "telemetry.csv")))
    assert telemetry[0] == ("time,frame,goal_x,lane_offset,d_vis_cm,curvature,confidence,"
                            "latency_ms,mode,obstacle_kind,obstacle_conf,behavior").split(",")
    assert telemetry[1][2:4] == ["0.12", "-1.8"] and telemetry[1][8:] == ["chain", "", "", ""]
    for name in ("raw.mp4", "overlay.mp4"):
        video = cv2.VideoCapture(str(tmp_path / "run" / name))
        assert video.get(cv2.CAP_PROP_FRAME_COUNT) == len(rows) - 1 == 4
    assert (tmp_path / "run" / "real.yaml").exists()


def test_dropped_frames_keep_numbers_in_step_with_the_video(tmp_path, monkeypatch):
    monkeypatch.setattr("src.recorder.run_recorder.QUEUE_FRAMES", 1)
    frame = np.zeros((720, 1280, 3), np.uint8)
    with RunRecorder(tmp_path / "run", 25) as recorder:
        for k in range(50):
            recorder.add(k / 25, frame, frame, 50, 0, Telemetry())
    with open(tmp_path / "run" / "commands.csv") as file:
        numbers = [int(row["frame"]) for row in csv.DictReader(file)]
    assert recorder.dropped > 0
    assert numbers == list(range(50 - recorder.dropped))


def test_recording_failure_is_reported_and_does_not_hang(tmp_path):
    with RunRecorder(tmp_path / "run", 25) as recorder:
        for k in range(100):
            recorder.add(k / 25, None, None, 50, 0, Telemetry())
    assert recorder.error


# Whole program against the fake car, in real time

class ScriptedWindow:
    """Presses keys at given frame numbers, then quits."""

    def __init__(self, keys, frames, on_frame=lambda index: None):
        self.keys, self.frames, self.on_frame, self.index = keys, frames, on_frame, 0

    def show(self, image):
        self.index += 1
        self.on_frame(self.index)
        return ord("q") if self.index >= self.frames else ord(self.keys.get(self.index, "\0"))


@pytest.fixture
def rig(config, monkeypatch):
    monkeypatch.chdir(ROOT)
    link_config, fake = make_fake(config)
    settings = load_driver_config("configs/driver.yaml")
    sim = fake.sim.config
    return link_config, fake, lambda: LaneDriver(settings, sim.car, sim.camera)


def run(rig, tmp_path, window, by_camera):
    link_config, fake, make_driver = rig
    with connect(link_config, lambda: fake) as (link, stream):
        stream.read(10)
        with RunRecorder(tmp_path / "run", 25) as recorder:
            drive(stream, link, window, recorder, make_driver if by_camera else None)
    with open(tmp_path / "run" / "telemetry.csv") as file:
        telemetry = list(csv.DictReader(file))
    with open(tmp_path / "run" / "commands.csv") as file:
        return list(csv.DictReader(file)), telemetry


def test_camera_drives_only_after_go_and_space_stops_it(rig, tmp_path):
    commands, telemetry = run(rig, tmp_path, ScriptedWindow({10: "g", 160: " "}, 200), True)
    speeds = [int(row["speed"]) for row in commands]
    assert not any(speeds[:10])
    assert all(speeds[12:150])
    assert not any(speeds[160:])
    assert telemetry[100]["mode"] in ("chain", "wall")
    assert abs(float(telemetry[100]["lane_offset"])) < 2
    fake = rig[1]
    assert fake.sim.ground_truth().progress_cm > 50
    assert fake.lane_exits == 0
    assert fake.sim.ground_truth().speed_cm_s < 1


def test_driving_by_keyboard(rig, tmp_path):
    commands, _ = run(rig, tmp_path, ScriptedWindow({2: "w", 3: "W", 4: "w", 5: "d"}, 30), False)
    assert (commands[-1]["wheel"], commands[-1]["speed"]) == ("60", "15")
    assert rig[1].sim.ground_truth().progress_cm > 2


def test_lost_video_stops_the_car_until_go(rig, tmp_path):
    fake = rig[1]
    real_read, broken = fake.read, []

    def read():
        if broken and time.monotonic() < broken[0] + 0.8:
            for command in fake._receive():
                fake.sim.send(*command)
            fake.sim.advance()
            time.sleep(0.04)
            raise_frozen.append(fake.sim.ground_truth().speed_cm_s)
            return read()
        return real_read()

    raise_frozen = []
    fake.read = read
    window = ScriptedWindow({5: "g"}, 120,
                            lambda k: broken.append(time.monotonic()) if k == 60 else None)
    commands, _ = run(rig, tmp_path, window, True)
    assert raise_frozen[0] > 5 and raise_frozen[-1] < 3
    assert int(commands[40]["speed"]) > 0
    assert int(commands[-1]["speed"]) == 0


def test_check_lists_only_what_failed(rig, tmp_path):
    link_config, fake, _ = rig
    answers = iter(["", "y", "n", "y", "?", "f", "n"])
    with connect(link_config, lambda: fake) as (link, stream):
        problems = check(link, stream, lambda _: next(answers), tmp_path / "check.jpg")
    assert len(problems) == 2
    assert "steer_left_byte" in problems[0] and "Wi-Fi" in problems[1]
    assert (tmp_path / "check.jpg").exists()


def test_check_does_not_trust_steps_after_the_motor_failed(rig, tmp_path):
    link_config, fake, _ = rig
    answers = iter(["", "y", "y", "y", "n"])
    with connect(link_config, lambda: fake) as (link, stream):
        problems = check(link, stream, lambda _: next(answers), tmp_path / "check.jpg")
    assert len(problems) == 2
    assert "Charge" in problems[0] and "not checked" in problems[1]


def test_check_reports_a_lost_connection_instead_of_asking(rig, tmp_path, monkeypatch):
    monkeypatch.setattr("tools.car.LOST_S", 0.5)
    link_config, fake, _ = rig
    real_read, questions = fake.read, []

    def read():
        return (False, None) if len(questions) >= 2 else real_read()

    def ask(question):
        questions.append(question)
        return "y"

    fake.read = read
    with connect(link_config, lambda: fake) as (link, stream):
        problems = check(link, stream, ask, tmp_path / "check.jpg")
    assert len(questions) == 2
    assert len(problems) == 1 and "lost during the 'right' step" in problems[0]


@pytest.mark.parametrize("answers, expected", [
    (["", "n", "f"], "full_speed_byte: 195"), (["", "b"], "full_speed_byte: 95"),
    (["", *"nnnnnnnn"], "never moved")])
def test_motor_power_rises_until_it_moves(rig, answers, expected):
    link_config, fake, _ = rig
    link_config = replace(link_config, full_speed_byte=192, max_speed_pct=100)
    replies = iter(answers)
    with connect(link_config, lambda: fake) as (link, stream):
        stream.read(10)
        assert expected in find_motor_start(link, stream, lambda _: next(replies))
    assert next(replies, None) is None


def test_motor_check_names_the_power_where_the_connection_fell(rig, monkeypatch):
    monkeypatch.setattr("tools.car.LOST_S", 0.5)
    link_config, fake, _ = rig
    real_read, questions = fake.read, []
    fake.read = lambda: (False, None) if len(questions) >= 2 else real_read()
    with connect(link_config, lambda: fake) as (link, stream):
        stream.read(10)
        result = find_motor_start(link, stream, lambda q: questions.append(q) or "n")
    assert "lost at power 144" in result


def test_latency_is_close_to_the_simulated_one(rig):
    link_config, fake, _ = rig
    with connect(link_config, lambda: fake) as (link, stream):
        delays = measure_latency(link, stream, 30)
    assert len(delays) >= 4
    simulated = fake.sim.config.car.command_latency_s
    assert simulated <= np.median(delays) <= simulated + 0.12
