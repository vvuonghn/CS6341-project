"""Unit tests for Tic-Tac-Toe board state extraction and symbol classification."""

import cv2
import numpy as np
import pytest
from board_state_extractor import BoardStateExtractor, BoardStateFilter
from simple_board_detector import SimpleBoardDetector, open_capture_device


def test_order_corners() -> None:
    """Verifies that arbitrary corner orderings are mapped to [TL, TR, BR, BL]."""
    # Rotated square corners:
    # TL: (150, 150), TR: (350, 100), BR: (400, 300), BL: (200, 350)
    canonical = np.array(
        [[150, 150], [350, 100], [400, 300], [200, 350]], dtype=np.float32
    )

    # Permutation 1: BL, TL, BR, TR
    perm1 = canonical[[3, 0, 2, 1]]
    ordered1 = BoardStateExtractor.order_corners(perm1)
    np.testing.assert_allclose(ordered1, canonical)

    # Permutation 2: BR, TR, BL, TL
    perm2 = canonical[[2, 1, 3, 0]]
    ordered2 = BoardStateExtractor.order_corners(perm2)
    np.testing.assert_allclose(ordered2, canonical)


def test_classify_cell_empty() -> None:
    """Verifies that blank or noisy background cells are classified as '.'."""
    extractor = BoardStateExtractor()
    blank_cell = np.ones((70, 70, 3), dtype=np.uint8) * 245
    symbol, conf = extractor.classify_cell(blank_cell)
    assert symbol == "."
    assert conf >= 0.8


def test_classify_cell_x() -> None:
    """Verifies that intersecting strokes are classified as 'X'."""
    extractor = BoardStateExtractor()
    cell = np.ones((70, 70, 3), dtype=np.uint8) * 245
    # Draw dark strokes on light paper
    cv2.line(cell, (15, 15), (55, 55), (10, 10, 10), 3)
    cv2.line(cell, (55, 15), (15, 55), (10, 10, 10), 3)

    symbol, conf = extractor.classify_cell(cell)
    assert symbol == "X"
    assert conf >= 0.6


def test_short_off_center_cross_stroke_in_a_board_cell() -> None:
    frame = np.full((300, 300, 3), 245, np.uint8)
    for edge in (100, 200):
        cv2.line(frame, (edge, 0), (edge, 299), (20,) * 3, 3)
        cv2.line(frame, (0, edge), (299, edge), (20,) * 3, 3)
    cv2.line(frame, (11, 21), (40, 63), (20,) * 3, 3)
    cv2.line(frame, (28, 15), (16, 32), (20,) * 3, 3)
    cv2.circle(frame, (150, 150), 20, (20,) * 3, 3)
    corners = np.float32([[0, 0], [299, 0], [299, 299], [0, 299]])
    assert BoardStateExtractor().extract_state(frame, corners).state_str == "X...O...."


def test_classify_cell_o() -> None:
    """Verifies that circular loop strokes are classified as 'O'."""
    extractor = BoardStateExtractor()
    cell = np.ones((70, 70, 3), dtype=np.uint8) * 245
    cv2.circle(cell, (35, 35), 20, (10, 10, 10), 3)

    symbol, conf = extractor.classify_cell(cell)
    assert symbol == "O"
    assert conf >= 0.6


def test_classify_cell_off_center_o() -> None:
    """Verifies that off-center circles are still recognized as 'O'."""
    extractor = BoardStateExtractor()
    cell = np.ones((70, 70, 3), dtype=np.uint8) * 245
    cv2.circle(cell, (26, 42), 17, (10, 10, 10), 3)

    symbol, conf = extractor.classify_cell(cell)
    assert symbol == "O"
    assert conf >= 0.55


@pytest.mark.parametrize(
    "draw_fn",
    [
        # Tall oval
        lambda im: cv2.ellipse(im, (35, 35), (14, 25), 0, 0, 360, (10, 10, 10), 3),
        # Wide oval
        lambda im: cv2.ellipse(im, (35, 35), (25, 14), 0, 0, 360, (10, 10, 10), 3),
        # Tilted 45-degree ellipse
        lambda im: cv2.ellipse(im, (35, 35), (15, 23), 45, 0, 360, (10, 10, 10), 3),
        # Thin pencil loop (1px stroke)
        lambda im: cv2.circle(im, (35, 35), 20, (10, 10, 10), 1),
        # Broken / unclosed hand-drawn loop (60 deg opening)
        lambda im: cv2.ellipse(im, (35, 35), (20, 20), 0, 30, 330, (10, 10, 10), 3),
    ],
)
def test_classify_cell_hand_drawn_o_shapes(draw_fn) -> None:
    """Verifies that diverse hand-drawn O shapes (ovals, thin strokes, broken loops) are recognized."""
    extractor = BoardStateExtractor()
    cell = np.ones((70, 70, 3), dtype=np.uint8) * 245
    draw_fn(cell)

    symbol, conf = extractor.classify_cell(cell)
    assert symbol == "O"
    assert conf >= 0.50


def test_configurable_threshold_overrides() -> None:
    """Verifies that custom thresholds can be supplied to tune detection sensitivity."""
    # Faint / fragmented mark with borderline correlation
    cell = np.zeros((70, 70), dtype=np.uint8)
    cv2.ellipse(cell, (35, 35), (12, 28), 35, 0, 270, 255, 1)

    # Standard extractor recognizes it
    standard = BoardStateExtractor()
    sym_std, conf_std = standard.classify_cell_patch(cell)
    assert sym_std == "O"

    # Strict extractor with impossibly high threshold rejects it
    strict = BoardStateExtractor(min_correlation_threshold=0.98, min_o_threshold=0.98)
    sym_strict, _ = strict.classify_cell_patch(cell)
    assert sym_strict == "."


def test_classify_cell_stray_grid_lines() -> None:
    """Verifies that residual dividing grid lines are cleanly rejected as '.'."""
    extractor = BoardStateExtractor()
    # Vertical grid line cutting through the side of the cell
    cell_vline = np.zeros((70, 70), dtype=np.uint8)
    cv2.line(cell_vline, (5, 0), (5, 70), 255, 4)
    sym, _ = extractor.classify_cell_patch(cell_vline)
    assert sym == "."

    # Horizontal grid line cutting through the top of the cell
    cell_hline = np.zeros((70, 70), dtype=np.uint8)
    cv2.line(cell_hline, (0, 6), (70, 6), 255, 4)
    sym, _ = extractor.classify_cell_patch(cell_hline)
    assert sym == "."


def test_classify_cell_sensor_noise() -> None:
    """Verifies that scattered noise speckles are rejected as '.'."""
    extractor = BoardStateExtractor()
    cell_noise = np.zeros((70, 70), dtype=np.uint8)
    cell_noise[10, 12] = 255
    cell_noise[30, 45] = 255
    cell_noise[55, 60] = 255
    sym, _ = extractor.classify_cell_patch(cell_noise)
    assert sym == "."


def _create_synthetic_board(state_pattern: str, angle_deg: float = 8.0) -> np.ndarray:
    """Helper to render a synthetic tilted Tic-Tac-Toe board with a given 9-char state.

    Args:
        state_pattern: 9-character string containing 'X', 'O', or '.'.
        angle_deg: Rotation angle of the board paper.

    Returns:
        480x640 BGR image containing the rendered board on a dark background.
    """
    assert len(state_pattern) == 9
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 240
    center_x, center_y = 320, 240

    canvas = np.zeros((480, 640), dtype=np.uint8)
    # White paper rectangle (260x260)
    cv2.rectangle(
        canvas,
        (center_x - 130, center_y - 130),
        (center_x + 130, center_y + 130),
        255,
        -1,
    )

    # 3x3 internal grid lines
    # Columns at -43 and +43 relative to center
    cv2.line(canvas, (center_x - 43, center_y - 120), (center_x - 43, center_y + 120), 0, 4)
    cv2.line(canvas, (center_x + 43, center_y - 120), (center_x + 43, center_y + 120), 0, 4)
    # Rows at -43 and +43 relative to center
    cv2.line(canvas, (center_x - 120, center_y - 43), (center_x + 120, center_y - 43), 0, 4)
    cv2.line(canvas, (center_x - 120, center_y + 43), (center_x + 120, center_y + 43), 0, 4)

    # Cell center offsets relative to (center_x, center_y)
    offsets = [-85, 0, 85]

    for idx, char in enumerate(state_pattern):
        r, c = divmod(idx, 3)
        cx = center_x + offsets[c]
        cy = center_y + offsets[r]

        if char == "X":
            cv2.line(canvas, (cx - 20, cy - 20), (cx + 20, cy + 20), 0, 4)
            cv2.line(canvas, (cx + 20, cy - 20), (cx - 20, cy + 20), 0, 4)
        elif char == "O":
            cv2.circle(canvas, (cx, cy), 22, 0, 4)

    # Rotate board onto camera frame
    rot_mat = cv2.getRotationMatrix2D((center_x, center_y), angle_deg, 1.0)
    rotated = cv2.warpAffine(canvas, rot_mat, (640, 480))
    frame[rotated == 0] = (30, 30, 30)
    return frame


def test_empty_board_extraction() -> None:
    """Verifies that an unmarked board correctly outputs '.........'."""
    frame = _create_synthetic_board(".........", angle_deg=5.0)
    detector = SimpleBoardDetector()
    board, _ = detector.detect_with_stages(frame)

    assert board is not None
    assert board.is_empty is True
    assert board.state_str == "........."


def test_complex_board_pattern_extraction() -> None:
    """Verifies accurate 9-symbol extraction on a populated board with X and O."""
    expected_state = "X...O...X"
    frame = _create_synthetic_board(expected_state, angle_deg=10.0)
    detector = SimpleBoardDetector()
    board, stages = detector.detect_with_stages(frame)

    assert board is not None
    assert board.is_empty is False
    assert board.state_str == expected_state
    assert len(board.state_str) == 9
    assert board.board_state is not None
    assert board.board_state.grid[0][0] == "X"
    assert board.board_state.grid[1][1] == "O"
    assert board.board_state.grid[2][2] == "X"


@pytest.mark.parametrize(
    "pattern,angle",
    [
        ("XOXOXOXOX", 12.0),
        ("...XXX...", -8.0),
        ("O..O..O..", 14.0),
        ("..X.X.X..", -10.0),
        (".X.O.X.O.", 5.0),
    ],
)
def test_parameterized_patterns(pattern: str, angle: float) -> None:
    """Verifies extraction across full boards, single lines, and various angles."""
    frame = _create_synthetic_board(pattern, angle_deg=angle)
    detector = SimpleBoardDetector()
    board, _ = detector.detect_with_stages(frame)

    assert board is not None
    assert board.state_str == pattern


def test_hashtag_with_center_x_bounding_box() -> None:
    """Verifies that a hashtag grid with a center X produces an upright box rather than a diamond."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 240
    # Hashtag grid
    cv2.line(frame, (273, 100), (273, 380), (30, 30, 30), 4)
    cv2.line(frame, (367, 100), (367, 380), (30, 30, 30), 4)
    cv2.line(frame, (180, 193), (460, 193), (30, 30, 30), 4)
    cv2.line(frame, (180, 287), (460, 287), (30, 30, 30), 4)
    # 'X' in center
    cv2.line(frame, (285, 205), (355, 275), (30, 30, 30), 4)
    cv2.line(frame, (355, 205), (285, 275), (30, 30, 30), 4)

    detector = SimpleBoardDetector()
    board, _ = detector.detect_with_stages(frame)

    assert board is not None
    # Angle must align with 0 deg (modulo 90) rather than a 45 deg diamond
    assert abs(board.angle_deg % 90.0) < 10.0 or abs(board.angle_deg % 90.0 - 90.0) < 10.0
    assert board.state_str == "....X...."


def test_perspective_printed_board_trapezoid() -> None:
    """Verifies that a perspective-distorted printed board trapezoid yields exact canonical corners without tilting."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 40
    # Perspective trapezoid: top narrower (200 to 440) at y=110, bottom wider (175 to 475) at y=370
    poly = np.array([[200, 110], [440, 95], [475, 360], [175, 375]], dtype=np.int32)
    cv2.fillPoly(frame, [poly], (240, 240, 240))

    detector = SimpleBoardDetector()
    board, _ = detector.detect_with_stages(frame)

    assert board is not None
    expected = np.array([[200, 110], [440, 95], [475, 360], [175, 375]])
    diff = np.abs(board.corners - expected)
    assert diff.max() <= 3


def test_printed_board_on_paper_desk() -> None:
    """Verifies that a printed board on a rectangular sheet of paper on a desk is detected rather than the paper boundary."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 80  # dark desk
    cv2.rectangle(frame, (170, 46), (470, 434), (255, 255, 255), -1)  # paper (Letter 300x388, aspect 1.29)
    # Printed board inside paper (200x200, aspect 1.00)
    cv2.rectangle(frame, (220, 140), (420, 340), (0, 0, 0), 4)
    cv2.line(frame, (286, 140), (286, 340), (0, 0, 0), 4)
    cv2.line(frame, (353, 140), (353, 340), (0, 0, 0), 4)
    cv2.line(frame, (220, 206), (420, 206), (0, 0, 0), 4)
    cv2.line(frame, (220, 273), (420, 273), (0, 0, 0), 4)
    # Draw 'X' in center cell
    cv2.line(frame, (300, 220), (340, 260), (0, 0, 0), 4)
    cv2.line(frame, (340, 220), (300, 260), (0, 0, 0), 4)

    detector = SimpleBoardDetector()
    board, _ = detector.detect_with_stages(frame)

    assert board is not None
    # Must localize to the board (~220, 140, 200, 200), not the paper (170, 46, 300, 388)
    bx, by, bw, bh = board.bounding_box
    assert abs(bx - 220) <= 8
    assert abs(by - 140) <= 8
    assert abs(bw - 200) <= 12
    assert abs(bh - 200) <= 12
    assert board.state_str == "....X...."


def test_create_pipeline_dashboard_rendering() -> None:
    """Verifies that the 6-panel composite dashboard renders with correct dimensions and zoomed-out Step 5."""
    det = SimpleBoardDetector()

    # Case 1: Active board detection
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 240
    cv2.rectangle(frame, (200, 100), (440, 340), (20, 20, 20), 4)
    cv2.line(frame, (280, 100), (280, 340), (20, 20, 20), 4)
    cv2.line(frame, (360, 100), (360, 340), (20, 20, 20), 4)
    cv2.line(frame, (200, 180), (440, 180), (20, 20, 20), 4)
    cv2.line(frame, (200, 260), (440, 260), (20, 20, 20), 4)
    cv2.line(frame, (295, 195), (345, 245), (20, 20, 20), 4)
    cv2.line(frame, (345, 195), (295, 245), (20, 20, 20), 4)

    board, stages = det.detect_with_stages(frame)
    assert board is not None
    dash = det.create_pipeline_dashboard(stages)
    assert dash.shape == (520, 1080, 3)

    # Case 2: Searching mode (no board present)
    empty_frame = np.ones((480, 640, 3), dtype=np.uint8) * 50
    board_none, stages_none = det.detect_with_stages(empty_frame)
    assert board_none is None
    dash_none = det.create_pipeline_dashboard(stages_none)
    assert dash_none.shape == (520, 1080, 3)


@pytest.mark.parametrize(
    "r,c,expected_state",
    [
        (0, 0, "X........"),
        (0, 2, "..X......"),
        (2, 0, "......X.."),
        (2, 2, "........X"),
    ],
)
def test_hashtag_with_corner_x_bounding_box(
    r: int, c: int, expected_state: str
) -> None:
    """Verifies that an 'X' in any corner cell does not twist the bounding box by 45 degrees."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 240
    # Hashtag grid
    cv2.line(frame, (280, 100), (280, 340), (20, 20, 20), 4)
    cv2.line(frame, (360, 100), (360, 340), (20, 20, 20), 4)
    cv2.line(frame, (200, 180), (440, 180), (20, 20, 20), 4)
    cv2.line(frame, (200, 260), (440, 260), (20, 20, 20), 4)

    # Corner center
    cy = [140, 220, 300][r]
    cx = [240, 320, 400][c]
    cv2.line(frame, (cx - 25, cy - 25), (cx + 25, cy + 25), (20, 20, 20), 5)
    cv2.line(frame, (cx + 25, cy - 25), (cx - 25, cy + 25), (20, 20, 20), 5)

    det = SimpleBoardDetector()
    board, _ = det.detect_with_stages(frame)

    assert board is not None
    assert abs(board.angle_deg) <= 2.5
    assert board.state_str == expected_state


def test_filter_transient_flicker_rejection() -> None:
    """Verifies that an isolated 1-frame disappearance of an O is filtered out."""
    filt = BoardStateFilter(window_size=30)
    # Establish stable state
    for _ in range(15):
        filt.update("X...O...X")
    assert filt.current_state == "X...O...X"

    # Single-frame noise: O drops to '.'
    flicker_state = filt.update("X.......X")
    assert filt.observed_state == "X.......X"
    assert filt.current_state == "X...O...X"
    assert flicker_state == "X...O...X"


def test_filter_temporary_hand_occlusion() -> None:
    """Verifies that brief loss of board detection does not clear robot game state."""
    filt = BoardStateFilter(window_size=30, max_lost_frames=15)
    for _ in range(10):
        filt.update("O..X..O..")
    assert filt.current_state == "O..X..O.."

    # Hand blocks camera for 5 frames
    for _ in range(5):
        st = filt.update(None)
        assert filt.observed_state == "Searching..."
        assert st == "O..X..O.."
    assert filt.current_state == "O..X..O.."


def test_filter_prolonged_lost_resets() -> None:
    """Verifies that prolonged absence of the board resets current state to Searching."""
    filt = BoardStateFilter(window_size=30, max_lost_frames=10)
    for _ in range(5):
        filt.update("XOXOXOXOX")
    assert filt.current_state == "XOXOXOXOX"

    # Board removed for 12 consecutive frames (> max_lost_frames)
    for _ in range(12):
        filt.update(None)
    assert filt.current_state == "Searching..."


def test_filter_game_state_transition() -> None:
    """Verifies that legitimate moves properly transition the current state once confirmed."""
    filt = BoardStateFilter(window_size=10)
    # Move 1: X in center
    for _ in range(10):
        filt.update("....X....")
    assert filt.current_state == "....X...."

    # Move 2: O placed in top-left
    for _ in range(10):
        filt.update("O...X....")
    assert filt.current_state == "O...X...."


def test_filter_whole_string_mode() -> None:
    """Verifies whole-string majority voting mode."""
    filt = BoardStateFilter(window_size=10, mode="whole_string")
    for _ in range(7):
        filt.update("X...O...X")
    for _ in range(3):
        filt.update(".........")
    assert filt.current_state == "X...O...X"


def test_detector_observed_vs_current_pipeline() -> None:
    """Verifies that SimpleBoardDetector populates both observed_state and current_state."""
    det = SimpleBoardDetector()
    frame = _create_synthetic_board("X...O...X", angle_deg=5.0)
    board, stages = det.detect_with_stages(frame)

    assert board is not None
    assert board.observed_state == "X...O...X"
    assert board.current_state == "X...O...X"
    assert stages.observed_state == "X...O...X"
    assert stages.current_state == "X...O...X"


def test_open_capture_device_fallback() -> None:
    """Verifies that open_capture_device returns (cap, False) gracefully when no camera exists."""
    cap, opened = open_capture_device(99)
    assert opened is False
    cap.release()
