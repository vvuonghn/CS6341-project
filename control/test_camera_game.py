"""Camera-game regressions with rendered frames and ideal joint feedback."""

import io
from contextlib import nullcontext, redirect_stdout
from itertools import chain, repeat
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from camera_game import open_board_camera
from so101_control import ArmModel, JOINTS, load_config, plan_board, play_game


def board_image(state):
    frame = np.full((480, 640, 3), 45, np.uint8)
    cv2.rectangle(frame, (170, 90), (470, 390), (245,) * 3, -1)
    for offset in (100, 200):
        cv2.line(frame, (170 + offset, 90), (170 + offset, 390), (0,) * 3, 4)
        cv2.line(frame, (170, 90 + offset), (470, 90 + offset), (0,) * 3, 4)
    for i, mark in enumerate(state):
        row, col = divmod(i, 3)
        x, y = 220 + 100 * col, 140 + 100 * row
        if mark == "O":
            cv2.circle(frame, (x, y), 24, (0,) * 3, 4)
        elif mark == "X":
            for dy in (24, -24):
                cv2.line(frame, (x - 24, y - dy), (x + 24, y + dy), (0,) * 3, 4)
    # camera_game rotates every frame 180 degrees; pre-rotate so it sees the board upright.
    return cv2.rotate(frame, cv2.ROTATE_180)


class CameraGameTests(unittest.TestCase):
    def test_full_game_from_images_through_arm_commands(self):
        folder = Path(__file__).parent
        config = load_config(folder / "draw_x_config.json")
        model = ArmModel(folder / "so101_new_calib.urdf", JOINTS, config["tool_link"], config["pen_length_m"])
        jobs = plan_board(model, config)
        start = dict.fromkeys(JOINTS, 0.0)
        joints = start.copy()
        robot = Mock(spec=["get_observation", "send_action"])
        robot.get_observation.side_effect = joints.copy

        def send(action):
            joints.update(action)
            return joints.copy()

        robot.send_action.side_effect = send
        states = [".........", "....X....", "O...X....", "O.X.X....", "OOX.X....", "OOX.X.X.."]
        capture = Mock()
        capture.read.side_effect = chain.from_iterable(repeat((True, board_image(s)), 12) for s in states)
        observer = Mock()
        with (patch("camera_game.cv2.VideoCapture", return_value=capture) as open_camera,
              patch("camera_game.serve_dashboard", return_value=nullcontext(Mock())),
              patch("builtins.input", return_value="") as clear,
              patch("so101_control.time.sleep"), redirect_stdout(io.StringIO()) as output):
            play_game(robot, model, config, jobs, start, observer, 0.1, camera=0, physical=True)

        open_camera.assert_called_once_with(0)
        self.assertEqual([call.args[0] for call in observer.begin_cell.call_args_list], [[1, 1], [2, 2], [0, 0]])
        self.assertEqual(clear.call_count, 3)
        self.assertTrue(robot.send_action.called)
        self.assertEqual(joints, start)
        self.assertIn("Robot wins.", output.getvalue())
        capture.release.assert_called_once()

    def test_invalid_or_fleeting_o_never_advances_turn(self):
        # Missing X, two Os, four legal frames, an occlusion, four more legal frames.
        lost = np.zeros((480, 640, 3), np.uint8)
        capture = Mock()
        capture.read.side_effect = chain(
            repeat((True, board_image("O........")), 6),
            repeat((True, board_image("OO..X....")), 6),
            repeat((True, board_image("O...X....")), 4),
            [(True, lost)],
            repeat((True, board_image("O...X....")), 4),
            [(False, None)],
        )
        with (patch("camera_game.cv2.VideoCapture", return_value=capture),
              patch("camera_game.serve_dashboard", return_value=nullcontext(Mock())),
              open_board_camera(0) as vision, self.assertRaisesRegex(RuntimeError, "frames")):
            vision.read_o("....X....")
