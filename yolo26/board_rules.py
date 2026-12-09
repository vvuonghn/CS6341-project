"""Pure board helpers (no cv2, no model): voting, whose turn, winner."""

from collections import Counter

# Folder names used by train.py: 0 empty, 1 O, 2 X.
CHAR = {"0": ".", "1": "O", "2": "X", "empty": ".", "o": "O", "x": "X"}
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def label_char(name):
    return CHAR[str(name).strip().lower()]


def vote(history):
    """Per-cell majority over recent frames. history: list of 9-char strings."""
    return "".join(Counter(frame[i] for frame in history).most_common(1)[0][0] for i in range(9))


def winner(board):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return "draw" if "." not in board else None


def status(board):
    """Robot plays X first, so equal counts mean the robot's turn.

    Returns (key, text): key is robot | human | over | bad.
    """
    x, o = board.count("X"), board.count("O")
    if x - o not in (0, 1):
        return "bad", f"Board unclear (X={x}, O={o}) - check camera"
    result = winner(board)
    if result:
        text = {"X": "Game over - robot wins", "O": "Game over - you win", "draw": "Game over - draw"}[result]
        return "over", text
    return ("robot", "Robot drawing") if x == o else ("human", "Your turn")


def place(board, index, mark):
    return board[:index] + mark + board[index + 1:]


def rows(board):
    return "\n".join(" ".join(board[r * 3:r * 3 + 3]) for r in range(3))


def new_o(board, seen):
    """Check what the camera saw after the human's move.

    Returns (index, None) when seen == board plus exactly one new O, else (None, reason).
    """
    diff = [i for i in range(9) if board[i] != seen[i]]
    if len(diff) == 1 and board[diff[0]] == "." and seen[diff[0]] == "O":
        return diff[0], None
    if not diff:
        return None, "No new O found. Draw one O in an empty square, then press the button again."
    squares = ", ".join(str(i + 1) for i in diff)
    return None, f"Camera does not match the game (differs at square {squares}). Fix the paper and press again."
