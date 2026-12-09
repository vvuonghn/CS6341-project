import threading
import time
import unittest

from yolo_vision import YoloVision


def start_read(vision, board):
    result = []
    thread = threading.Thread(target=lambda: result.append(vision.read_o(board)))
    thread.start()
    deadline = time.time() + 2
    while not vision.waiting and time.time() < deadline:
        time.sleep(0.01)
    return thread, result


class YoloVisionTest(unittest.TestCase):
    def test_detects_only_after_press(self):
        calls = []
        vision = YoloVision(lambda cells: (calls.append(cells), ("X...O....", [1.0] * 9))[1])
        thread, result = start_read(vision, "X........")
        time.sleep(0.1)
        self.assertEqual(calls, [])
        self.assertEqual(vision.state[0], "human")
        vision.press()
        thread.join(2)
        self.assertEqual(result, [4])
        self.assertEqual(calls, [[1, 2, 3, 4, 5, 6, 7, 8]])  # only the empty squares
        self.assertEqual(vision.board, "X...O....")
        self.assertEqual(vision.state[0], "robot")

    def test_bad_reading_keeps_waiting_then_accepts(self):
        seen = iter(["X........", "X...O...."])
        vision = YoloVision(lambda cells: (next(seen), [1.0] * 9))
        thread, result = start_read(vision, "X........")
        vision.press()
        deadline = time.time() + 2
        while "No new O" not in vision.message and time.time() < deadline:
            time.sleep(0.01)
        self.assertIn("No new O", vision.message)
        self.assertTrue(thread.is_alive())
        while not vision.waiting and time.time() < deadline:
            time.sleep(0.01)
        vision.press()
        thread.join(2)
        self.assertEqual(result, [4])

    def test_wait_for_start_blocks_until_start(self):
        vision = YoloVision(lambda cells: self.fail("must not detect"))
        done = []
        thread = threading.Thread(target=lambda: (vision.wait_for_start(), done.append(1)))
        thread.start()
        time.sleep(0.3)
        self.assertEqual(done, [])
        self.assertEqual(vision.state[0], "ready")
        vision.start()
        thread.join(2)
        self.assertEqual(done, [1])
        self.assertEqual(vision.state[0], "robot")

    def test_wait_press_and_announce(self):
        vision = YoloVision(lambda cells: self.fail("must not detect"))
        vision.announce("robot", "Draw X in square 5", "hint")
        self.assertEqual((vision.state, vision.message), (("robot", "Draw X in square 5"), "hint"))
        done = []
        thread = threading.Thread(target=lambda: (vision.wait_press(), done.append(1)))
        thread.start()
        deadline = time.time() + 2
        while not vision.waiting and time.time() < deadline:
            time.sleep(0.01)
        vision.press()
        thread.join(2)
        self.assertEqual(done, [1])

    def test_press_while_robot_turn_is_ignored(self):
        vision = YoloVision(lambda cells: self.fail("must not detect"))
        vision.press()
        self.assertFalse(vision.pressed)

    def test_detect_x_flag(self):
        calls = []
        detect = lambda cells: (calls.append(cells), ("X........", [1.0] * 9))[1]
        YoloVision(detect, detect_x=False, settle=0).wait_for_board("X........")
        self.assertEqual(calls, [])
        vision = YoloVision(detect, detect_x=True, settle=0)
        vision.wait_for_board("." * 9)  # nothing drawn yet: no detection
        self.assertEqual(calls, [])
        vision.wait_for_board("X........")
        self.assertEqual(calls, [[0]])  # only the square just drawn
        self.assertIn("verified", vision.message)

    def test_known_marks_are_not_reread(self):
        # Camera "sees" the old X as empty, but that square is not classified, so it is ignored.
        vision = YoloVision(lambda cells: ("....O....", [1.0] * 9))
        thread, result = start_read(vision, "X........")
        vision.press()
        thread.join(2)
        self.assertEqual(result, [4])

    def test_detect_x_mismatch_only_warns(self):
        vision = YoloVision(lambda cells: (".........", [1.0] * 9), detect_x=True, settle=0)
        vision.wait_for_board("X........")
        self.assertIn("Warning", vision.message)
        self.assertEqual(vision.board, "X........")


if __name__ == "__main__":
    unittest.main()
