import cv2
import numpy as np
import pytest

from tools.calibrate_camera import calibrate
from tools.measure_sheet import flatten, load_image, measure


def test_measures_a_photographed_sheet(track):
    sheet = track.render(10)
    corners = np.float32([[60, 80], [640, 40], [760, 1000], [20, 960]])
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [700, 0], [700, 1000], [0, 1000]]),
                                         corners)
    photo = cv2.warpPerspective(sheet, matrix, (800, 1060), borderValue=(130, 130, 130))
    stats = measure(flatten(photo, corners, track.size_cm))
    assert stats.lane_width_cm[1] == pytest.approx(track.lane_width_cm, abs=0.5)
    low, high = track.dash_length_cm
    assert low - 0.4 < stats.dash_length_cm[1] < high + 0.6


def test_blank_sheet_is_an_error():
    with pytest.raises(ValueError, match="fewer than 5"):
        measure(np.full((300, 300, 3), 200, np.uint8))


def test_reads_hebrew_file_names(tmp_path):
    path = tmp_path / "תמונה.png"
    cv2.imencode(".png", np.zeros((20, 30, 3), np.uint8))[1].tofile(path)
    assert load_image(str(path), 0).shape == (20, 30, 3)


def draw_board(cell):
    board = np.full((9 * cell, 12 * cell), 255, np.uint8)
    for row in range(7):
        for column in range(10):
            if (row + column) % 2 == 0:
                cv2.rectangle(board, ((column + 1) * cell, (row + 1) * cell),
                              ((column + 2) * cell - 1, (row + 2) * cell - 1), 0, -1)
    return board


def board_views(matrix, distortion, size):
    """Pictures of a 9x6 chessboard, drawn through a known lens."""
    cell = 40
    board = draw_board(cell)
    u, v = np.meshgrid(np.arange(size[0], dtype=float), np.arange(size[1], dtype=float))
    rays = cv2.undistortPoints(np.stack([u.ravel(), v.ravel()], 1)[:, None], matrix, distortion)
    rays = np.column_stack([rays.reshape(-1, 2), np.ones(u.size)])
    for tilt, turn, x, y in [(0, 0, 0, 0), (.4, 0, -4, 1), (-.4, 0, 4, 1), (0, .4, -3, -2),
                             (0, -.4, 3, -2), (.3, .3, -5, 2), (-.3, .3, 5, 2), (.3, -.3, 0, 3),
                             (-.3, -.3, -5, -2), (.2, .5, 4, -3)]:
        rotation = cv2.Rodrigues(np.array([tilt, turn, 0.1]))[0]
        origin = np.array([x, y, 28.0])
        depth = (rotation[:, 2] @ origin) / (rays @ rotation[:, 2])
        on_board = (rays * depth[:, None] - origin) @ rotation
        pixel = (on_board[:, :2] / 2.5 * cell + [6 * cell, 4.5 * cell]).astype(np.float32)
        image = cv2.remap(board, pixel[:, 0].reshape(u.shape), pixel[:, 1].reshape(u.shape),
                          cv2.INTER_LINEAR, borderValue=170)
        yield cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def test_calibration_recovers_a_known_lens():
    matrix = np.array([[400.0, 0, 330], [0, 400, 170], [0, 0, 1]])
    distortion = np.array([-0.15, 0.02, 0, 0, 0])
    result = calibrate(board_views(matrix, distortion, (640, 360)), (9, 6), 2.5)
    assert result.error_px < 0.5
    assert result.matrix[0, 0] == pytest.approx(400, rel=0.03)
    assert result.matrix[0, 2] == pytest.approx(330, abs=8)
    assert result.distortion[0] == pytest.approx(-0.15, abs=0.04)


def test_too_few_views_is_an_error():
    with pytest.raises(ValueError, match="different views"):
        calibrate([np.zeros((100, 100, 3), np.uint8)], (9, 6), 2.5)
