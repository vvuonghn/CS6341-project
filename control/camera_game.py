"""Play from a camera, optionally using the SO-101 controller to draw X."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
import threading

import cv2

from tictactoe import place, play

# The standalone CV scripts use sibling imports inside cv/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cv"))
from simple_board_detector import SimpleBoardDetector
from web_board_detector import serve_dashboard


def board_text(state):
    """9-character board -> three printed rows; anything else is printed as is."""
    if not state or len(state) != 9:
        return state or "no board"
    return "\n".join(" | ".join(state[i:i + 3]) for i in (0, 3, 6))


class BoardCamera:
    def __init__(self, capture, dashboard):
        self.capture = capture
        self.dashboard = dashboard
        self.detector = SimpleBoardDetector()
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.turn = 0
        self.observed = None
        self.stable = None
        self.streak = 0
        self.error = None

    def stream(self):
        """Own capture and detection even while gameplay waits for input or moves the arm."""
        last_turn = None
        try:
            while not self.stop.is_set():
                with self.condition:
                    turn = self.turn
                if turn != last_turn:
                    self.detector.state_filter.reset()
                    last_turn = turn
                ok, frame = self.capture.read()
                if not ok:
                    raise RuntimeError("Camera stopped delivering frames.")
                frame = cv2.rotate(frame, cv2.ROTATE_180)
                board, stages = self.detector.detect_with_stages(frame)
                self.dashboard.publish(stages)
                observed = board.observed_state if board else None
                stable = observed if board and observed == board.current_state else None
                with self.condition:
                    if turn == self.turn:
                        self.observed = observed
                        self.streak = self.streak + 1 if stable == self.stable else 1
                        self.stable = stable
                        self.condition.notify_all()
                self.stop.wait(0.066)
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def wait_for(self, allowed):
        """Count only consecutive frames captured after this turn started."""
        with self.condition:
            self.turn += 1
            self.stable = None
            self.streak = 0
            while not self.condition.wait_for(
                lambda: self.error is not None or (self.streak >= 5 and self.stable in allowed),
                timeout=3,
            ):
                print(f"Camera sees:\n{board_text(self.observed)}\nStill waiting.", flush=True)
            if self.error is not None:
                raise self.error
            return self.stable

    def wait_for_board(self, expected):
        print(f"Waiting for camera to confirm:\n{board_text(expected)}", flush=True)
        self.wait_for({expected})

    def read_o(self, board):
        print("Draw one O in an empty square and clear the board area.", flush=True)
        moves = {place(board, i, "O"): i for i, mark in enumerate(board) if mark == "."}
        return moves[self.wait_for(moves)]


@contextmanager
def open_board_camera(index):
    if index < 0:
        raise ValueError("Choose a nonnegative camera index.")
    capture = cv2.VideoCapture(index)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera {index}. Check the index and camera permissions.")
        with serve_dashboard() as dashboard:
            vision = BoardCamera(capture, dashboard)
            worker = threading.Thread(target=vision.stream, daemon=True)
            worker.start()
            try:
                yield vision
            finally:
                vision.stop.set()
                worker.join()
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description="Play on paper with the camera and draw the suggested Xs by hand.")
    parser.add_argument("--camera", required=True, type=int)
    args = parser.parse_args()
    with open_board_camera(args.camera) as vision:
        def draw_cell(row, column):
            print(f"Draw X in square {3 * row + column + 1}, then let the camera see it.", flush=True)

        play(draw_cell, vision)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Game stopped.")
