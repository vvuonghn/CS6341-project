"""Board state extraction for Tic-Tac-Toe using normalized kernel correlation and morphological CV."""

from collections import Counter, deque
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(slots=True)
class BoardState:
    """Holds the extracted Tic-Tac-Toe board state and visualization artifacts."""

    state_str: str  # 9-character string: 'O', 'X', or '.'
    grid: list[list[str]]  # 3x3 grid representation
    confidences: list[float]  # Confidence score (0.0 to 1.0) for each cell
    warped_board: np.ndarray  # Warped square image (target_size x target_size)
    annotated_warped: np.ndarray  # Warped board with cell borders and labels overlaid


class BoardStateExtractor:
    """Extracts 3x3 Tic-Tac-Toe state using perspective rectification, grid filtering, and template correlation."""

    def __init__(
        self,
        board_size_px: int = 300,
        template_size: int = 48,
        min_correlation_threshold: float = 0.25,
        min_o_threshold: float = 0.22,
        cell_margin_ratio: float = 0.15,
        min_stroke_pixels: int = 20,
    ) -> None:
        """Initializes board state extractor parameters and standardizes classification kernels.

        Args:
            board_size_px: Dimension (width and height) for warped board image.
            template_size: Normalized dimension for symbol correlation kernels.
            min_correlation_threshold: Correlation score threshold below which a cell is empty ('.').
            min_o_threshold: Specific correlation threshold for accepting 'O' marks.
            cell_margin_ratio: Inset margin fraction to guard cell interiors against grid boundaries.
            min_stroke_pixels: Minimum stroke pixel count to distinguish mark components from sensor noise.
        """
        self.board_size_px = board_size_px
        self.template_size = template_size
        self.min_correlation_threshold = min_correlation_threshold
        self.min_o_threshold = min_o_threshold
        self.cell_margin_ratio = cell_margin_ratio
        self.min_stroke_pixels = min_stroke_pixels

        # Synthesize canonical X template
        ts = self.template_size
        self.x_template = np.zeros((ts, ts), dtype=np.uint8)
        cv2.line(self.x_template, (3, 3), (ts - 4, ts - 4), 255, 4)
        cv2.line(self.x_template, (ts - 4, 3), (3, ts - 4), 255, 4)
        self.x_blur = cv2.GaussianBlur(
            self.x_template.astype(np.float32), (7, 7), 2.0
        )

        # Canonical O template (standard radius 19, thickness 4)
        self.o_template = np.zeros((ts, ts), dtype=np.uint8)
        cv2.circle(self.o_template, (ts // 2, ts // 2), 19, 255, 4)
        self.o_blur = cv2.GaussianBlur(
            self.o_template.astype(np.float32), (7, 7), 2.0
        )

        # Multi-scale and multi-orientation template bank for robust 'O' recognition:
        # Handles small, large, oval, and tilted hand-drawn loops
        self.o_blurs: list[np.ndarray] = [self.o_blur]

        # Additional circle variations (small and large)
        for r_o, th_o in [(15, 3), (23, 4)]:
            t = np.zeros((ts, ts), dtype=np.uint8)
            cv2.circle(t, (ts // 2, ts // 2), r_o, 255, th_o)
            self.o_blurs.append(
                cv2.GaussianBlur(t.astype(np.float32), (7, 7), 2.0)
            )

        # Oval variations (tall, wide, and diagonal ellipses)
        for rx, ry, ang in [
            (15, 21, 0),
            (21, 15, 0),
            (16, 22, 45),
            (16, 22, -45),
        ]:
            t = np.zeros((ts, ts), dtype=np.uint8)
            cv2.ellipse(t, (ts // 2, ts // 2), (rx, ry), ang, 0, 360, 255, 4)
            self.o_blurs.append(
                cv2.GaussianBlur(t.astype(np.float32), (7, 7), 2.0)
            )

    @staticmethod
    def order_corners(corners: np.ndarray) -> np.ndarray:
        """Orders 4 arbitrary quadrilateral corners into [TL, TR, BR, BL].

        Args:
            corners: Input array of shape (4, 2) or (4, 1, 2).

        Returns:
            np.ndarray of shape (4, 2) with dtype float32 ordered canonically.
        """
        pts = corners.reshape(4, 2).astype(np.float32)

        # Sum of coordinates: Top-Left has minimum (x + y), Bottom-Right has maximum (x + y)
        s = pts.sum(axis=1)
        tl = pts[np.argmin(s)]
        br = pts[np.argmax(s)]

        # Difference (y - x): Top-Right has minimum (y - x), Bottom-Left has maximum (y - x)
        diff = pts[:, 1] - pts[:, 0]
        tr = pts[np.argmin(diff)]
        bl = pts[np.argmax(diff)]

        return np.array([tl, tr, br, bl], dtype=np.float32)

    def warp_board(self, frame: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """Applies perspective transformation to rectify the board quadrilateral to a square.

        Args:
            frame: Input BGR image from camera.
            corners: 4 board corners detected in the frame.

        Returns:
            Warped BGR image of shape (board_size_px, board_size_px, 3).
        """
        ordered_src = self.order_corners(corners)
        size = self.board_size_px
        dst_pts = np.array(
            [
                [0.0, 0.0],
                [float(size - 1), 0.0],
                [float(size - 1), float(size - 1)],
                [0.0, float(size - 1)],
            ],
            dtype=np.float32,
        )

        matrix = cv2.getPerspectiveTransform(ordered_src, dst_pts)
        warped = cv2.warpPerspective(
            frame, matrix, (size, size), flags=cv2.INTER_LINEAR
        )
        return warped

    def classify_cell_patch(self, patch_binary: np.ndarray) -> tuple[str, float]:
        """Classifies a binary cell patch as 'O', 'X', or '.' using normalized kernel correlation.

        Args:
            patch_binary: Binary image of cell where ink strokes are 255.

        Returns:
            Tuple of (symbol, confidence), where symbol is in {'O', 'X', '.'}.
        """
        if patch_binary.size == 0 or cv2.countNonZero(patch_binary) < self.min_stroke_pixels:
            return ".", 1.0

        # Connected component analysis: isolate internal symbol from dividing grid lines
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            patch_binary
        )
        valid_indices: list[int] = []

        ph, pw = patch_binary.shape
        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            # Ignore tiny noise speckles
            if area < self.min_stroke_pixels:
                continue

            # Identify grid dividing lines: thin lines spanning entire height/width or with extreme line aspect ratio
            thin_vertical = (h >= ph - 3) and (w < pw * 0.35)
            thin_horizontal = (w >= pw - 3) and (h < ph * 0.35)
            aspect = max(w, h) / max(1, min(w, h))

            if thin_vertical or thin_horizontal or (aspect > 4.5):
                continue

            valid_indices.append(i)

        if not valid_indices:
            return ".", 1.0

        # Construct clean mask from valid symbol component(s)
        clean_component = np.zeros_like(patch_binary)
        for idx in valid_indices:
            clean_component[labels == idx] = 255

        x1 = min(stats[i][0] for i in valid_indices)
        y1 = min(stats[i][1] for i in valid_indices)
        x2 = max(stats[i][0] + stats[i][2] for i in valid_indices)
        y2 = max(stats[i][1] + stats[i][3] for i in valid_indices)

        crop = clean_component[y1:y2, x1:x2]
        ch, cw = crop.shape
        if ch == 0 or cw == 0:
            return ".", 1.0

        # Square pad to preserve natural symbol aspect ratio
        max_dim = max(ch, cw)
        padded = np.zeros((max_dim, max_dim), dtype=np.uint8)
        dy = (max_dim - ch) // 2
        dx = (max_dim - cw) // 2
        padded[dy : dy + ch, dx : dx + cw] = crop

        # Normalize to template dimensions
        resized = cv2.resize(
            padded,
            (self.template_size, self.template_size),
            interpolation=cv2.INTER_AREA,
        )
        _, normalized_binary = cv2.threshold(resized, 40, 255, cv2.THRESH_BINARY)

        # Smooth for correlation tolerance
        norm_blur = cv2.GaussianBlur(
            normalized_binary.astype(np.float32), (7, 7), 2.0
        )

        # Compute 2D normalized cross-correlation
        score_x = float(
            cv2.matchTemplate(norm_blur, self.x_blur, cv2.TM_CCOEFF_NORMED)[0][0]
        )
        score_o = max(
            float(cv2.matchTemplate(norm_blur, tmpl, cv2.TM_CCOEFF_NORMED)[0][0])
            for tmpl in self.o_blurs
        )

        # Check topological enclosure (presence of inner hole)
        has_inner_hole = False
        _, hier = cv2.findContours(
            normalized_binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hier is not None and len(hier) > 0:
            for h_entry in hier[0]:
                if h_entry[3] != -1:
                    has_inner_hole = True
                    break

        # If a verified enclosed hole exists and correlation isn't strongly X, boost O confidence
        if has_inner_hole and score_x < 0.20:
            score_o = max(score_o, 0.70)

        # 1. Clear X detection
        if score_x > score_o and score_x >= self.min_correlation_threshold:
            return "X", float(score_x)

        # 2. Clear O detection (matching any template in bank or having enclosed hole)
        if score_o >= self.min_o_threshold and score_o > score_x:
            return "O", float(score_o)

        # 3. Otherwise cell is empty
        max_score = max(score_x, score_o)
        conf = max(0.6, 1.0 - max(0.0, max_score))
        return ".", float(conf)

    def classify_cell(self, cell_bgr: np.ndarray) -> tuple[str, float]:
        """Convenience method to classify a standalone BGR cell image."""
        if cell_bgr.size == 0:
            return ".", 1.0

        gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            4,
        )
        return self.classify_cell_patch(thresh)

    def extract_state(
        self, frame: np.ndarray, corners: np.ndarray
    ) -> BoardState:
        """Warps the board, filters grid lines, partitions 9 cells, and extracts state string.

        Args:
            frame: Input BGR image containing the detected board.
            corners: 4 corners of the detected board contour.

        Returns:
            BoardState containing state_str, grid, confidences, and annotated images.
        """
        warped = self.warp_board(frame, corners)
        annotated_warped = warped.copy()

        # Binarize warped board
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            4,
        )

        cell_dim = self.board_size_px // 3
        margin_px = int(cell_dim * self.cell_margin_ratio)

        state_chars: list[str] = []
        confidences: list[float] = []
        grid: list[list[str]] = [[] for _ in range(3)]

        for r in range(3):
            for c in range(3):
                # Full cell coordinates in warped space
                full_y1, full_y2 = r * cell_dim, (r + 1) * cell_dim
                full_x1, full_x2 = c * cell_dim, (c + 1) * cell_dim

                # Inset region with increased margins
                inner_y1 = full_y1 + margin_px
                inner_y2 = full_y2 - margin_px
                inner_x1 = full_x1 + margin_px
                inner_x2 = full_x2 - margin_px

                cell_patch = thresh[inner_y1:inner_y2, inner_x1:inner_x2]

                # Classify cell patch
                symbol, conf = self.classify_cell_patch(cell_patch)

                state_chars.append(symbol)
                confidences.append(conf)
                grid[r].append(symbol)

                # Draw cell inner inspection box (15% margin visualization)
                cv2.rectangle(
                    annotated_warped,
                    (inner_x1, inner_y1),
                    (inner_x2, inner_y2),
                    (0, 255, 255),
                    1,
                )

                # Soft tint for recognized marks (keeps original drawn strokes 100% visible)
                if symbol in ("X", "O"):
                    tint_color = (0, 220, 0) if symbol == "X" else (0, 140, 255)
                    overlay = annotated_warped.copy()
                    cv2.rectangle(
                        overlay,
                        (inner_x1, inner_y1),
                        (inner_x2, inner_y2),
                        tint_color,
                        -1,
                    )
                    cv2.addWeighted(
                        overlay, 0.20, annotated_warped, 0.80, 0, annotated_warped
                    )

                # Cell index in top-right corner
                cell_idx = r * 3 + c
                cv2.putText(
                    annotated_warped,
                    f"c{cell_idx}",
                    (full_x2 - 18, full_y1 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.32,
                    (140, 140, 140),
                    1,
                    cv2.LINE_AA,
                )

                # Classification badge in top-left corner
                if symbol == "X":
                    badge_text = f"X {int(conf * 100)}%"
                    badge_color = (0, 230, 0)
                elif symbol == "O":
                    badge_text = f"O {int(conf * 100)}%"
                    badge_color = (0, 150, 255)
                else:
                    badge_text = "."
                    badge_color = (130, 130, 130)

                (tw, th), _ = cv2.getTextSize(
                    badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1
                )
                cv2.rectangle(
                    annotated_warped,
                    (full_x1 + 3, full_y1 + 3),
                    (full_x1 + 3 + tw + 4, full_y1 + 3 + th + 4),
                    (20, 20, 20),
                    -1,
                )
                cv2.putText(
                    annotated_warped,
                    badge_text,
                    (full_x1 + 5, full_y1 + 3 + th + 1),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    badge_color,
                    1,
                    cv2.LINE_AA,
                )

        # Overlay standard 3x3 grid dividing lines
        for i in range(1, 3):
            cv2.line(
                annotated_warped,
                (i * cell_dim, 0),
                (i * cell_dim, self.board_size_px),
                (0, 220, 255),
                2,
            )
            cv2.line(
                annotated_warped,
                (0, i * cell_dim),
                (self.board_size_px, i * cell_dim),
                (0, 220, 255),
                2,
            )

        state_str = "".join(state_chars)

        return BoardState(
            state_str=state_str,
            grid=grid,
            confidences=confidences,
            warped_board=warped,
            annotated_warped=annotated_warped,
        )


class BoardStateFilter:
    """Sliding-window temporal state estimator stabilizing board marks against sensor noise and camera motion."""

    def __init__(
        self,
        window_size: int = 30,
        max_lost_frames: int = 30,
        mode: str = "per_cell",
    ) -> None:
        """Initializes the temporal filter.

        Args:
            window_size: Number of past observation frames for majority voting (default 30).
            max_lost_frames: Consecutive undetected frames before transitioning current state to 'Searching...'.
            mode: Voting strategy, either 'per_cell' (independent cell majority) or 'whole_string' (most frequent 9-char string).
        """
        self.window_size = window_size
        self.max_lost_frames = max_lost_frames
        self.mode = mode
        self.history: deque[str] = deque(maxlen=window_size)
        self.observed_state: str = "Searching..."
        self.current_state: str = "Searching..."
        self.consecutive_lost: int = 0

    def update(self, observed: str | None) -> str:
        """Updates the temporal filter with a new frame observation and returns stabilized current state.

        Args:
            observed: 9-character string ('X', 'O', '.') or None/Searching when no board is detected.

        Returns:
            Stabilized 9-character current state string, or 'Searching...' if board is untracked.
        """
        if observed is None or len(observed) != 9 or observed == "Searching...":
            self.observed_state = "Searching..."
            self.consecutive_lost += 1
            if self.consecutive_lost >= self.max_lost_frames or not self.history:
                self.current_state = "Searching..."
            return self.current_state

        self.observed_state = observed
        self.consecutive_lost = 0
        self.history.append(observed)

        if self.mode == "whole_string":
            counts = Counter(self.history)
            winner, _ = counts.most_common(1)[0]
            self.current_state = winner
            return self.current_state

        # Per-cell majority voting with latching hysteresis
        stabilized: list[str] = []
        for i in range(9):
            counts = Counter(s[i] for s in self.history)
            top_count = counts.most_common(1)[0][1]
            tied = [c for c, cnt in counts.items() if cnt == top_count]
            if len(tied) == 1:
                stabilized.append(tied[0])
            elif (
                self.current_state != "Searching..."
                and len(self.current_state) == 9
                and self.current_state[i] in tied
            ):
                # Hysteresis: retain previous state to prevent 50/50 oscillation
                stabilized.append(self.current_state[i])
            else:
                # Prefer real marks ('X', 'O') over '.' if tied
                non_empty = [c for c in tied if c != "."]
                stabilized.append(non_empty[0] if non_empty else tied[0])

        self.current_state = "".join(stabilized)
        return self.current_state

    @property
    def stability(self) -> float:
        """Returns the fraction of frames in the history matching current_state."""
        if not self.history or self.current_state == "Searching...":
            return 0.0
        return sum(1 for s in self.history if s == self.current_state) / len(self.history)

    def reset(self) -> None:
        """Clears the observation history and resets states."""
        self.history.clear()
        self.observed_state = "Searching..."
        self.current_state = "Searching..."
        self.consecutive_lost = 0
