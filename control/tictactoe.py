"""Console tic-tac-toe. Board strings use the vision pipeline's row-major X/O/. format."""

from functools import lru_cache


LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8),
         (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6))
# Break ties between equally good moves deterministically.
MOVE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)


def outcome(board):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    if "." not in board:
        return "draw"
    return None


def place(board, index, mark):
    return board[:index] + mark + board[index + 1:]


@lru_cache(maxsize=None)
def score(board, turn):
    """Minimax value from X's perspective, with earlier wins worth more."""
    result = outcome(board)
    if result == "draw":
        return 0
    if result:
        magnitude = 1 + board.count(".")
        return magnitude if result == "X" else -magnitude

    opponent = "O" if turn == "X" else "X"
    values = (score(place(board, i, turn), opponent) for i in MOVE_ORDER if board[i] == ".")
    return max(values) if turn == "X" else min(values)


def choose_x(board):
    """Choose an empty square on a nonterminal board on X's turn."""
    return max((i for i in MOVE_ORDER if board[i] == "."),
               key=lambda i: score(place(board, i, "X"), "O"))


def show_board(board):
    cells = [str(i + 1) if mark == "." else mark for i, mark in enumerate(board)]
    print("\n".join(" | ".join(cells[i:i + 3]) for i in (0, 3, 6)), flush=True)


def play(draw_cell, vision=None):
    """Call draw_cell(row, column) for X and commit the move after it returns."""
    board = "." * 9
    turn = "X"
    print("Robot plays X first. You play O. Empty squares are numbered 1–9.")
    show_board(board)
    if vision is not None:
        vision.wait_for_board(board)
    while True:
        if turn == "X":
            index = choose_x(board)
            print(f"Robot drawing X in square {index + 1}.", flush=True)
            draw_cell(*divmod(index, 3))
            if vision is not None:
                vision.wait_for_board(place(board, index, "X"))
        elif vision is not None:
            index = vision.read_o(board)
        else:
            try:
                entry = input("Enter your O square when clear of the arm (1-9, q to quit): ").strip()
            except EOFError:
                entry = "q"
            if entry.lower() == "q":
                print("Game ended.")
                return
            if entry not in tuple("123456789"):
                print("Enter one square number from 1 to 9.")
                continue
            index = int(entry) - 1
            if board[index] != ".":
                print("That square is occupied.")
                continue
        board = place(board, index, turn)
        show_board(board)
        result = outcome(board)
        if result:
            print({"X": "Robot wins.", "O": "You win.", "draw": "Draw."}[result])
            return
        turn = "O" if turn == "X" else "X"
