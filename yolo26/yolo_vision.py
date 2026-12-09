"""Vision for tictactoe.play() that detects only on request (no camera/GUI imports).

Same interface as control/camera_game.BoardCamera: wait_for_board(expected) and read_o(board).
  - Robot turn: nothing is detected while the arm draws. With detect_x, one check runs after
    the arm is done; a mismatch only warns, the game keeps its own board.
  - Human turn: wait for press() (the Gradio button), detect once, accept board + one new O.
"""

import threading
import time

from board_rules import new_o, place, rows, status, winner


class YoloVision:
    def __init__(self, detect, detect_x=False, settle=0.5):
        self.detect = detect  # (cell indexes) -> (9-char board, 9 confidences); classifies only those cells
        self.detect_x = detect_x
        self.settle = settle
        self.condition = threading.Condition()
        self.board = "." * 9  # the game's own board, never overwritten by the camera
        self.seen, self.conf = None, [0.0] * 9
        self.state = ("ready", "Preparing...")
        self.message = ""
        self.started = threading.Event()
        self.waiting = self.pressed = False
        self.error = None

    def show(self, board):
        with self.condition:
            self.board = board
            self.state = status(board) if winner(board) else ("robot", "Robot turn")

    def start(self):
        """The Start button: lets the game begin (replaces typing MOVE)."""
        self.started.set()

    def wait_for_start(self):
        with self.condition:
            self.state = ("ready", "Check the camera, then press Start")
        while not self.started.wait(0.2):
            if self.error is not None:
                raise self.error
        self.show(self.board)

    def announce(self, key, text, message=""):
        """Set the banner (key: robot | human | ready | over | bad) and the note under it."""
        with self.condition:
            self.state = (key, text)
            self.message = message

    def wait_press(self):
        """Block until the player presses the button."""
        with self.condition:
            self.waiting, self.pressed = True, False
            while not self.pressed:
                if self.error is not None:
                    raise self.error
                self.condition.wait(0.2)
            self.waiting = False

    def say(self, text):
        with self.condition:
            self.message = text

    def press(self):
        """The 'I drew my O' button; ignored unless it is the human's turn."""
        with self.condition:
            if self.waiting:
                self.pressed = True
                self.condition.notify_all()

    def look(self, known, cells):
        """Classify only `cells`; every other square keeps what the game already knows."""
        got, conf = self.detect(cells)
        seen = "".join(got[i] if i in cells else known[i] for i in range(9))
        with self.condition:
            self.seen, self.conf = seen, conf
        return seen

    def wait_for_board(self, expected):
        drawn = [i for i in range(9) if self.board[i] != expected[i]]
        self.show(expected)
        if not (self.detect_x and drawn):
            return
        time.sleep(self.settle)
        seen = self.look(expected, drawn)  # only the square just drawn
        if seen == expected:
            self.say("X verified by camera.")
        else:
            squares = ", ".join(str(i + 1) for i in drawn)
            self.say(f"Warning: camera did not see the X in square {squares}.\nCamera sees:\n{rows(seen)}")

    def read_o(self, board):
        with self.condition:
            self.state = ("human", "Your turn")
            self.message = "Draw one O, clear your hand, then press the button."
        while True:
            self.wait_press()
            empty = [i for i in range(9) if board[i] == "."]  # marks already on the board are not re-read
            try:
                seen = self.look(board, empty)
            except RuntimeError as error:  # camera problem: tell the player, keep the game alive
                self.say(f"Camera error: {error} Fix it and press the button again.")
                continue
            index, problem = new_o(board, seen)
            if index is not None:
                self.say("")
                self.show(place(board, index, "O"))
                return index
            self.say(f"{problem}\nCamera sees:\n{rows(seen)}")
