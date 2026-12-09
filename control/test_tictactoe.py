import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from so101_control import play_game
from tictactoe import choose_x, outcome, place, play


class GameplayTests(unittest.TestCase):
    def test_every_human_reply_from_empty_board(self):
        endings = set()

        def visit(board):
            index = choose_x(board)
            self.assertEqual(board[index], ".")
            board = place(board, index, "X")
            if outcome(board):
                endings.add(outcome(board))
                return
            for i, mark in enumerate(board):
                if mark == ".":
                    reply = place(board, i, "O")
                    if outcome(reply):
                        endings.add(outcome(reply))
                    else:
                        visit(reply)

        visit("." * 9)
        self.assertEqual(endings, {"X", "draw"})

    def test_console_to_arm_with_invalid_and_occupied_input(self):
        jobs = [{"cell": [i // 3, i % 3], "plan": [i]} for i in range(9)]
        observer = Mock()
        starts = []
        strokes = []
        with (patch("builtins.input", side_effect=["bad", "5", "1", "2"]),
              patch("so101_control.read_joints", return_value={}),
              patch("so101_control.validate_board_transfers"),
              patch("so101_control.draw_x", side_effect=lambda robot, plan, **kw: strokes.extend(plan)),
              patch("so101_control.move_to_start", side_effect=lambda robot, start, **kw: starts.append(start)),
              redirect_stdout(io.StringIO()) as output):
            play_game(Mock(), Mock(), {}, jobs, "home", observer, 1)
        self.assertEqual(strokes, [4, 8, 0])  # paper squares 5, 3, 7 -> robot cells
        self.assertEqual(starts, ["home"] * 3)
        self.assertIn("occupied", output.getvalue())
        self.assertIn("Robot wins.", output.getvalue())

    def test_draw_failure_stops_game_before_next_turn(self):
        with (patch("builtins.input") as prompt, redirect_stdout(io.StringIO()),
              self.assertRaises(RuntimeError)):
            play(Mock(side_effect=RuntimeError("arm timeout")))
        prompt.assert_not_called()
