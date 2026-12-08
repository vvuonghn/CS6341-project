"""Real-time camera feed detecting and bounding a Tic-Tac-Toe board with stage visualization."""

import argparse
from dataclasses import dataclass
import time
import cv2
import numpy as np
from board_state_extractor import BoardState, BoardStateExtractor, BoardStateFilter


@dataclass(slots=True)
class DetectedBoard:
    """Represents a detected board candidate in pixel coordinates."""

    corners: np.ndarray  # Shape: (4, 2)
    bounding_box: tuple[int, int, int, int]  # (x, y, w, h)
    angle_deg: float
    area: float
    is_empty: bool
    state_str: str = "........."
    observed_state: str = "........."
    current_state: str = "........."
    board_state: BoardState | None = None


@dataclass(slots=True)
class PipelineStages:
    """Holds intermediate images generated at each stage of the CV pipeline."""

    raw: np.ndarray
    blurred_gray: np.ndarray
    edges_dilated: np.ndarray
    adaptive_thresh: np.ndarray
    roi_with_margins: np.ndarray
    final_annotated: np.ndarray
    state_str: str = "........."
    observed_state: str = "Searching..."
    current_state: str = "Searching..."


class SimpleBoardDetector:
    """Detects rectangular/square boards using rotation-tolerant contour analysis."""

    def __init__(
        self,
        min_area_ratio: float = 0.03,
        max_area_ratio: float = 0.95,
        max_aspect_ratio: float = 1.25,
        state_extractor: BoardStateExtractor | None = None,
        state_filter: BoardStateFilter | None = None,
    ) -> None:
        """Initializes detector thresholds and temporal state filter.

        Args:
            min_area_ratio: Minimum board area as a fraction of the camera frame.
            max_area_ratio: Maximum board area as a fraction of the camera frame.
            max_aspect_ratio: Maximum ratio between longest and shortest edge.
            state_extractor: Custom BoardStateExtractor instance or None for default.
            state_filter: Custom BoardStateFilter instance or None for default 30-frame window.
        """
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.state_extractor = (
            state_extractor
            if state_extractor is not None
            else BoardStateExtractor()
        )
        self.state_filter = (
            state_filter
            if state_filter is not None
            else BoardStateFilter()
        )

    def _evaluate_roi_and_margins(
        self, roi: np.ndarray
    ) -> tuple[bool, np.ndarray]:
        """Evaluates whether the board interior contains pen markings and visualizes margins."""
        if roi.size == 0:
            placeholder = np.zeros((200, 200, 3), dtype=np.uint8)
            cv2.putText(
                placeholder,
                "No Board ROI",
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
            return False, placeholder

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            4,
        )

        # Crop inward by 15% to ignore outer border lines / paper edges
        h, w = thresh.shape
        margin_y = int(h * 0.15)
        margin_x = int(w * 0.15)
        inner_y1, inner_y2 = margin_y, max(h - margin_y, margin_y + 1)
        inner_x1, inner_x2 = margin_x, max(w - margin_x, margin_x + 1)
        inner_region = thresh[inner_y1:inner_y2, inner_x1:inner_x2]

        # Visualization: thresholded ROI with margin box overlaid
        roi_vis = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(
            roi_vis,
            (inner_x1, inner_y1),
            (inner_x2, inner_y2),
            (0, 255, 255),  # Yellow margin box
            2,
        )

        if inner_region.size == 0:
            return False, roi_vis

        stroke_pixels = cv2.countNonZero(inner_region)
        fill_ratio = stroke_pixels / float(inner_region.size)
        is_empty = fill_ratio < 0.02

        cv2.putText(
            roi_vis,
            f"Strokes: {fill_ratio * 100:.1f}%",
            (8, max(20, margin_y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0) if is_empty else (0, 165, 255),
            1,
            cv2.LINE_AA,
        )

        return is_empty, roi_vis

    @staticmethod
    def _align_board_orientation(
        hull: np.ndarray,
        rotated_rect: tuple[tuple[float, float], tuple[float, float], float],
        edges: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Aligns bounding box with internal grid lines to avoid 45-degree diamond collapse on crosses/hashtags."""
        (cx, cy), (w, h), angle = rotated_rect
        x, y, bw, bh = cv2.boundingRect(hull)

        eh, ew = edges.shape
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(ew, x + bw), min(eh, y + bh)
        roi_edges = edges[y1:y2, x1:x2]

        if roi_edges.size == 0:
            box = cv2.boxPoints(rotated_rect)
            ordered = BoardStateExtractor.order_corners(box.astype(np.float32)).astype(np.int32)
            tl, tr = ordered[0], ordered[1]
            a = float(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))
            if abs(a) <= 2.5:
                a = 0.0
            return ordered, a

        lines = cv2.HoughLinesP(
            roi_edges, 1, np.pi / 180, threshold=15, minLineLength=15, maxLineGap=10
        )
        if lines is None or len(lines) == 0:
            norm_angle = angle % 90.0
            if 35.0 <= norm_angle <= 55.0:
                best_angle = 0.0
            elif abs(norm_angle) <= 2.5 or abs(norm_angle - 90.0) <= 2.5:
                best_angle = 0.0
            else:
                best_angle = float(angle)
            M = cv2.getRotationMatrix2D((cx, cy), -best_angle, 1.0)
            pts_homo = np.hstack([hull.reshape(-1, 2), np.ones((len(hull), 1))])
            rot_pts = (M @ pts_homo.T).T
            rx, ry, rw, rh = cv2.boundingRect(rot_pts.astype(np.float32))
            rot_box = np.array(
                [
                    [rx, ry],
                    [rx + rw, ry],
                    [rx + rw, ry + rh],
                    [rx, ry + rh],
                ],
                dtype=np.float32,
            )
            M_inv = cv2.getRotationMatrix2D((cx, cy), best_angle, 1.0)
            box_homo = np.hstack([rot_box, np.ones((4, 1))])
            unrot_box = (M_inv @ box_homo.T).T
            ordered = BoardStateExtractor.order_corners(unrot_box.astype(np.float32)).astype(np.int32)
            return ordered, best_angle

        dim = max(bw, bh)
        c1_angle = angle % 90.0
        c2_angle = (angle + 45.0) % 90.0

        fam1_angles: list[float] = []
        fam1_weights: list[float] = []
        fam2_angles: list[float] = []
        fam2_weights: list[float] = []

        score1 = 0.0
        score2 = 0.0
        long_score1 = 0.0
        long_score2 = 0.0

        for l in lines:
            lx1, ly1, lx2, ly2 = l[0]
            length = float(np.hypot(lx2 - lx1, ly2 - ly1))
            line_ang = float(np.degrees(np.arctan2(ly2 - ly1, lx2 - lx1))) % 90.0

            diff1 = min(abs(line_ang - c1_angle), 90.0 - abs(line_ang - c1_angle))
            diff2 = min(abs(line_ang - c2_angle), 90.0 - abs(line_ang - c2_angle))

            # Categorize lines into candidate orientation families
            if diff1 < 16.0:
                score1 += length
                if length >= 0.25 * dim:
                    long_score1 += length
                delta = (line_ang - c1_angle + 45.0) % 90.0 - 45.0
                fam1_angles.append(delta)
                fam1_weights.append(length)

            if diff2 < 16.0:
                score2 += length
                if length >= 0.25 * dim:
                    long_score2 += length
                delta = (line_ang - c2_angle + 45.0) % 90.0 - 45.0
                fam2_angles.append(delta)
                fam2_weights.append(length)

        # Distinguish structural grid lines from diagonal cell strokes (e.g. corner 'X' marks):
        # Spanning grid lines have length >= 0.25 * dim; isolated 'X' diagonals do not.
        if long_score2 > long_score1:
            use_family = 2
        elif long_score1 > long_score2:
            use_family = 1
        elif score2 >= score1:
            use_family = 2
        else:
            use_family = 1

        # Compute board angle STRICTLY from the winning family (do not pollute with 'X' diagonals)
        if use_family == 2:
            mean_delta = float(np.average(fam2_angles, weights=fam2_weights)) if fam2_weights else 0.0
            best_angle = float(c2_angle + mean_delta)
        else:
            mean_delta = float(np.average(fam1_angles, weights=fam1_weights)) if fam1_weights else 0.0
            best_angle = float(c1_angle + mean_delta)

        # Normalize to [-45, 45] and snap near-upright angles to 0.0
        best_angle = (best_angle + 45.0) % 90.0 - 45.0
        if abs(best_angle) <= 2.5:
            best_angle = 0.0

        M = cv2.getRotationMatrix2D((cx, cy), -best_angle, 1.0)
        pts_homo = np.hstack([hull.reshape(-1, 2), np.ones((len(hull), 1))])
        rot_pts = (M @ pts_homo.T).T

        rx, ry, rw, rh = cv2.boundingRect(rot_pts.astype(np.float32))
        rot_box = np.array(
            [
                [rx, ry],
                [rx + rw, ry],
                [rx + rw, ry + rh],
                [rx, ry + rh],
            ],
            dtype=np.float32,
        )

        M_inv = cv2.getRotationMatrix2D((cx, cy), best_angle, 1.0)
        box_homo = np.hstack([rot_box, np.ones((4, 1))])
        unrot_box = (M_inv @ box_homo.T).T
        ordered_box = BoardStateExtractor.order_corners(unrot_box.astype(np.float32)).astype(np.int32)
        return ordered_box, best_angle

    def detect_with_stages(
        self, frame: np.ndarray
    ) -> tuple[DetectedBoard | None, PipelineStages]:
        """Runs board detection and returns intermediate pipeline frames for visual inspection.

        Args:
            frame: Input BGR image from the camera.

        Returns:
            A tuple of (DetectedBoard if found else None, PipelineStages instance).
        """
        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_h * frame_w
        annotated = frame.copy()

        # Stage 1 & 2: Grayscale and Gaussian Blur
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred_gray = cv2.GaussianBlur(gray, (7, 7), 0)

        # Stage 3: Canny Edge Detection & Morphological Dilation
        edges = cv2.Canny(blurred_gray, 30, 110)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges_dilated = cv2.dilate(edges, kernel, iterations=1)

        # Stage 4: Full-frame Adaptive Threshold (Strokes isolation)
        adaptive_thresh = cv2.adaptiveThreshold(
            blurred_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            17,
            4,
        )

        # Stage 5 & 6: Contour extraction, Board localization, and ROI inspection
        # Close small edge gaps where dark grid lines meet a light paper boundary.
        connected_edges = cv2.morphologyEx(edges_dilated, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            connected_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )

        best_board: DetectedBoard | None = None
        max_valid_area = 0.0
        roi_with_margins: np.ndarray | None = None

        for cnt in contours:
            area = cv2.contourArea(cnt)
            area_ratio = area / frame_area

            if not (self.min_area_ratio <= area_ratio <= self.max_area_ratio):
                continue

            # Convex Hull eliminates waviness in hand-drawn strokes
            hull = cv2.convexHull(cnt)
            rotated_rect = cv2.minAreaRect(hull)
            _, (rect_w, rect_h), angle = rotated_rect

            if rect_w == 0 or rect_h == 0:
                continue

            aspect = max(rect_w, rect_h) / min(rect_w, rect_h)
            if aspect > self.max_aspect_ratio:
                continue

            # Prioritize 4-corner polygon approximation (exact quad corners for perspective paper/board)
            peri = cv2.arcLength(hull, True)
            quad_corners: np.ndarray | None = None
            for eps in (0.02, 0.03, 0.04):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad_area = cv2.contourArea(approx)
                    approx_rect = cv2.minAreaRect(approx.astype(np.float32))
                    min_area = approx_rect[1][0] * approx_rect[1][1]
                    # Rotated quad fills >= 75% of its minimum area bounding rectangle
                    if min_area > 0 and (quad_area / min_area >= 0.75):
                        quad_corners = approx.reshape(4, 2).astype(np.int32)
                        break

            if quad_corners is not None:
                box_corners = BoardStateExtractor.order_corners(
                    quad_corners.astype(np.float32)
                ).astype(np.int32)
                tl, tr, br, bl = box_corners
                raw_angle = float(np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0])))
                if abs(raw_angle) <= 2.5:
                    angle = 0.0
                else:
                    angle = raw_angle
            else:
                box_corners, angle = self._align_board_orientation(
                    hull, rotated_rect, edges
                )
            hull_area = rect_w * rect_h

            if hull_area > max_valid_area:
                max_valid_area = hull_area
                x, y, w, h = cv2.boundingRect(box_corners)

                board_state = self.state_extractor.extract_state(
                    frame, box_corners
                )
                roi_with_margins = board_state.annotated_warped
                is_empty = board_state.state_str == "........."
                observed_state = board_state.state_str

                best_board = DetectedBoard(
                    corners=box_corners,
                    bounding_box=(x, y, w, h),
                    angle_deg=float(angle),
                    area=float(hull_area),
                    is_empty=is_empty,
                    state_str=observed_state,
                    observed_state=observed_state,
                    current_state=observed_state,
                    board_state=board_state,
                )

        # Update temporal state filter once per frame with the winning detection
        if best_board is not None:
            current_state = self.state_filter.update(best_board.observed_state)
            best_board.current_state = current_state
            best_board.state_str = current_state
        else:
            current_state = self.state_filter.update(None)

        if roi_with_margins is None:
            # Fallback placeholder when no candidate board is identified
            roi_with_margins = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
            cv2.putText(
                roi_with_margins,
                "No Board Detected Yet",
                (40, frame_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
            )
            observed_state = "Searching..."

        # Stage 6: Annotated final frame
        if best_board is not None:
            status_color = (0, 255, 0) if best_board.is_empty else (0, 215, 255)
            label = (
                f"BOARD: EMPTY ({int(best_board.angle_deg)} deg)"
                if best_board.is_empty
                else f"CUR: {best_board.current_state} | OBS: {best_board.observed_state}"
            )

            cv2.polylines(
                annotated,
                [best_board.corners.reshape((-1, 1, 2))],
                isClosed=True,
                color=status_color,
                thickness=3,
            )

            for pt in best_board.corners:
                cv2.circle(annotated, tuple(pt), 6, (0, 0, 255), -1)

            bx, by, _, _ = best_board.bounding_box
            cv2.putText(
                annotated,
                label,
                (max(10, bx), max(25, by - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                status_color,
                2,
            )
        else:
            cv2.putText(
                annotated,
                "Searching for board (place paper in view)...",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
            )

        stages = PipelineStages(
            raw=frame,
            blurred_gray=blurred_gray,
            edges_dilated=edges_dilated,
            adaptive_thresh=adaptive_thresh,
            roi_with_margins=roi_with_margins,
            final_annotated=annotated,
            state_str=best_board.current_state if best_board else current_state,
            observed_state=best_board.observed_state if best_board else "Searching...",
            current_state=best_board.current_state if best_board else current_state,
        )

        return best_board, stages

    def detect(self, frame: np.ndarray) -> tuple[DetectedBoard | None, np.ndarray]:
        """Convenience wrapper returning only the final annotated frame."""
        board, stages = self.detect_with_stages(frame)
        return board, stages.final_annotated

    @staticmethod
    def create_pipeline_dashboard(
        stages: PipelineStages,
        panel_size: tuple[int, int] = (360, 260),
    ) -> np.ndarray:
        """Assembles all 6 pipeline stages into a labeled 2x3 composite dashboard image.

        Args:
            stages: The PipelineStages dataclass holding all 6 intermediate images.
            panel_size: Width and height (w, h) of each individual sub-panel.

        Returns:
            A composite 3-channel BGR image containing all 6 labeled stages.
        """
        def format_panel(img: np.ndarray, title: str, subtitle: str) -> np.ndarray:
            if len(img.shape) == 2:
                bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            else:
                bgr = img.copy()

            panel = cv2.resize(bgr, panel_size, interpolation=cv2.INTER_AREA)

            # Top banner
            cv2.rectangle(panel, (0, 0), (panel_size[0], 34), (20, 20, 20), -1)
            cv2.putText(
                panel,
                title,
                (8, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                subtitle,
                (8, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (180, 180, 180),
                1,
                cv2.LINE_AA,
            )
            # Subtle border around each panel
            cv2.rectangle(
                panel, (0, 0), (panel_size[0] - 1, panel_size[1] - 1), (60, 60, 60), 1
            )
            return panel

        def format_rectified_panel(
            img: np.ndarray,
            title: str,
            subtitle: str,
            state_str: str,
            observed_str: str = "",
        ) -> np.ndarray:
            panel_w, panel_h = panel_size
            panel = np.ones((panel_h, panel_w, 3), dtype=np.uint8) * 22

            # Top banner
            banner_h = 34
            cv2.rectangle(panel, (0, 0), (panel_w, banner_h), (26, 26, 30), -1)
            cv2.putText(
                panel,
                title,
                (8, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                subtitle,
                (8, 29),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (180, 180, 180),
                1,
                cv2.LINE_AA,
            )

            # Usable display region below banner with aspect-ratio preservation
            avail_h = panel_h - banner_h - 10
            b_size = min(204, avail_h)
            bx = (panel_w - b_size) // 2
            by = banner_h + (avail_h - b_size) // 2 + 5

            if img is None or img.size == 0 or np.all(img == 0):
                cv2.putText(
                    panel,
                    "Searching for board...",
                    (bx - 10, by + b_size // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (120, 120, 120),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    panel,
                    "Place paper in camera view",
                    (bx - 25, by + b_size // 2 + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (90, 90, 90),
                    1,
                    cv2.LINE_AA,
                )
            else:
                bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if len(img.shape) == 2 else img
                b_resized = cv2.resize(
                    bgr, (b_size, b_size), interpolation=cv2.INTER_AREA
                )
                panel[by : by + b_size, bx : bx + b_size] = b_resized
                cv2.rectangle(
                    panel,
                    (bx - 1, by - 1),
                    (bx + b_size, by + b_size),
                    (90, 90, 90),
                    1,
                )

                # Left side legend
                cv2.putText(
                    panel,
                    "LEGEND",
                    (10, by + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.33,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA,
                )
                cv2.circle(panel, (16, by + 34), 4, (0, 220, 0), -1)
                cv2.putText(
                    panel,
                    "X mark",
                    (26, by + 37),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.31,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
                cv2.circle(panel, (16, by + 54), 4, (0, 140, 255), -1)
                cv2.putText(
                    panel,
                    "O mark",
                    (26, by + 57),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.31,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
                cv2.circle(panel, (16, by + 74), 4, (120, 120, 120), -1)
                cv2.putText(
                    panel,
                    "Empty",
                    (26, by + 77),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.31,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
                cv2.rectangle(panel, (12, by + 90), (20, by + 98), (0, 255, 255), 1)
                cv2.putText(
                    panel,
                    "Cell ROI",
                    (26, by + 97),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.31,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )

                # Right side 3x3 state matrix
                cv2.putText(
                    panel,
                    "CURRENT",
                    (bx + b_size + 14, by + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.33,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA,
                )
                if state_str and len(state_str) == 9:
                    for r in range(3):
                        row_slice = state_str[r * 3 : (r + 1) * 3]
                        row_display = " ".join(row_slice)
                        cv2.putText(
                            panel,
                            row_display,
                            (bx + b_size + 14, by + 38 + r * 18),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.38,
                            (0, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )

                if observed_str:
                    cv2.putText(
                        panel,
                        "OBSERVED",
                        (bx + b_size + 14, by + 104),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.30,
                        (180, 180, 180),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        panel,
                        observed_str[:9],
                        (bx + b_size + 14, by + 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.33,
                        (0, 220, 0),
                        1,
                        cv2.LINE_AA,
                    )

            # Outer border around entire panel
            cv2.rectangle(
                panel, (0, 0), (panel_w - 1, panel_h - 1), (60, 60, 60), 1
            )
            return panel

        p1 = format_panel(stages.raw, "1. RAW INPUT", "Original unmodified camera feed")
        p2 = format_panel(stages.blurred_gray, "2. GAUSSIAN BLUR", "Grayscale + 7x7 filter to smooth paper grain")
        p3 = format_panel(stages.edges_dilated, "3. CANNY EDGES", "Intensity gradients + 3x3 morphological dilation")
        p4 = format_panel(stages.adaptive_thresh, "4. ADAPTIVE THRESHOLD", "Gaussian local window isolating pen strokes")
        p5 = format_rectified_panel(
            stages.roi_with_margins,
            "5. RECTIFIED BOARD & EVALUATION",
            "Zoomed-out canonical 3x3 view with cell margin inspection",
            stages.current_state,
            stages.observed_state,
        )
        p6 = format_panel(stages.final_annotated, "6. FINAL DETECTION", "Oriented polygon + live 9-char state string")

        row1 = np.hstack([p1, p2, p3])
        row2 = np.hstack([p4, p5, p6])
        return np.vstack([row1, row2])


def open_capture_device(source: int | str = 0) -> tuple[cv2.VideoCapture, bool]:
    """Opens a camera device, video file, or stream URL with automatic index probing.

    Args:
        source: Camera device index (int) or file/stream path (str).

    Returns:
        Tuple of (cv2.VideoCapture, is_opened_bool).
    """
    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        return cap, True

    # If default index 0 was requested but failed, probe common alternative indices 1 and 2
    if isinstance(source, int) and source == 0:
        for probe_idx in (1, 2):
            test_cap = cv2.VideoCapture(probe_idx)
            if test_cap.isOpened():
                print(
                    f"[INFO] Camera index 0 unavailable; automatically connected to camera index {probe_idx}."
                )
                return test_cap, True
            test_cap.release()

    return cap, False


def main() -> None:
    """Captures camera feed and streams observed and current states to the console in real-time."""
    parser = argparse.ArgumentParser(
        description="Tic-Tac-Toe state detector printing observed vs current state to console."
    )
    parser.add_argument(
        "--camera",
        "-c",
        default="0",
        help="Camera device index (0, 1, 2), video file path, or stream URL (default: 0)",
    )
    args = parser.parse_args()
    camera_source: int | str = (
        int(args.camera) if args.camera.isdigit() else args.camera
    )

    detector = SimpleBoardDetector()
    cap, opened = open_capture_device(camera_source)

    if not opened:
        print(
            f"\n[WARNING] Camera source '{camera_source}' not found.\n"
            "Generating synthetic board feed for testing...\n"
        )

    synthetic_angle = 0
    frame_count = 0
    print("==========================================================")
    print("Tic-Tac-Toe State Detector (Observed vs Current State)")
    print(f"Video Source: {camera_source}")
    print("Press Ctrl+C to terminate.")
    print("==========================================================\n")

    try:
        while True:
            if cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue
            else:
                frame_count += 1
                # Fallback: synthetic moving board with simulated transient 1-frame flicker every 35 frames
                frame = np.ones((480, 640, 3), dtype=np.uint8) * 240
                center_x = int(320 + 35 * np.sin(np.radians(synthetic_angle)))
                synthetic_angle = (synthetic_angle + 2) % 360

                M = cv2.getRotationMatrix2D((center_x, 240), 12, 1.0)
                canvas = np.zeros((480, 640), dtype=np.uint8)
                cv2.rectangle(canvas, (center_x - 130, 110), (center_x + 130, 370), 255, -1)
                cv2.line(canvas, (center_x - 45, 120), (center_x - 45, 360), 0, 4)
                cv2.line(canvas, (center_x + 45, 120), (center_x + 45, 360), 0, 4)
                cv2.line(canvas, (center_x - 120, 195), (center_x + 120, 195), 0, 4)
                cv2.line(canvas, (center_x - 120, 285), (center_x + 120, 285), 0, 4)

                # Draw an X in top-left cell (row 0, col 0)
                cv2.line(canvas, (center_x - 100, 140), (center_x - 60, 180), 0, 4)
                cv2.line(canvas, (center_x - 60, 140), (center_x - 100, 180), 0, 4)

                # Draw an O in center cell (row 1, col 1) - simulate transient drop every 35 frames
                if frame_count % 35 != 0:
                    cv2.circle(canvas, (center_x, 240), 22, 0, 4)

                # Draw an X in bottom-right cell (row 2, col 2)
                cv2.line(canvas, (center_x + 60, 305), (center_x + 100, 345), 0, 4)
                cv2.line(canvas, (center_x + 100, 305), (center_x + 60, 345), 0, 4)

                rotated = cv2.warpAffine(canvas, M, (640, 480))
                frame[rotated == 0] = (30, 30, 30)

            board, stages = detector.detect_with_stages(frame)

            # Print observed and current state directly to console output
            print(
                f"Observed: {stages.observed_state} | Current: {stages.current_state}",
                flush=True,
            )

            time.sleep(0.066)  # ~15 FPS

    except KeyboardInterrupt:
        print("\nStopping detector.")
    finally:
        if cap.isOpened():
            cap.release()


if __name__ == "__main__":
    main()
