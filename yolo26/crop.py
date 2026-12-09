"""Click grid boundaries once, then crop every frame into folders 1..9.

Example: python yolo26/crop.py yolo26/frame/20261209_005344_004472
Click all 12 perimeter intersections clockwise, starting at the top-left.
Top: 1..4; right: 5..7; bottom (right to left): 8..10; left (up): 11..12.
Do not click the top-left again. Enter: crop; U: undo; R: reset; Q: quit.
Keep the board and camera fixed throughout the input sequence.
"""

import argparse
import json
from pathlib import Path
import select
import sys

import cv2
import numpy as np


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
PROMPTS = [
    "1/12: TOP-LEFT corner",
    "2/12: TOP edge, first column boundary",
    "3/12: TOP edge, second column boundary",
    "4/12: TOP-RIGHT corner",
    "5/12: RIGHT edge, first row boundary",
    "6/12: RIGHT edge, second row boundary",
    "7/12: BOTTOM-RIGHT corner",
    "8/12: BOTTOM edge, right internal boundary (move LEFT)",
    "9/12: BOTTOM edge, left internal boundary",
    "10/12: BOTTOM-LEFT corner",
    "11/12: LEFT edge, lower internal boundary (move UP)",
    "12/12: LEFT edge, upper internal boundary",
]


def read_key(delay=20):
    """Accept keys from the image window or line input from a focused terminal."""
    key = cv2.waitKey(delay) & 0xFF
    if key != 255:
        return key
    if sys.stdin.isatty():
        try:
            ready, _, _ = select.select([sys.stdin], [], [], 0)
            if ready:
                line = sys.stdin.readline()
                if line:
                    command = line.strip().lower()
                    return ord(command[0]) if command else 13
        except (OSError, ValueError):
            pass
    return 255


def make_grid(points):
    """Use all four edges and intersect internal lines, supporting perspective."""
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (12, 2):
        raise ValueError("Select exactly 12 perimeter points")
    grid = np.zeros((4, 4, 2), dtype=np.float32)
    grid[0] = points[:4]
    grid[:, 3] = points[[3, 4, 5, 6]]
    grid[3] = points[[9, 8, 7, 6]]
    grid[:, 0] = points[[0, 11, 10, 9]]
    for row in (1, 2):
        horizontal = np.cross(np.append(grid[row, 0], 1), np.append(grid[row, 3], 1))
        for column in (1, 2):
            vertical = np.cross(np.append(grid[0, column], 1), np.append(grid[3, column], 1))
            intersection = np.cross(horizontal, vertical)
            if abs(intersection[2]) < 1e-8:
                raise ValueError("Grid lines do not intersect. Press R and click again.")
            grid[row, column] = intersection[:2] / intersection[2]
    return grid


def cell_corners(grid, row, column):
    return np.array([grid[row, column], grid[row, column + 1],
                     grid[row + 1, column + 1], grid[row + 1, column]], dtype=np.float32)


def validate_grid(grid, shape):
    height, width = shape[:2]
    if np.any(grid[:, :, 0] < 0) or np.any(grid[:, :, 0] > width - 1) or np.any(grid[:, :, 1] < 0) or np.any(grid[:, :, 1] > height - 1):
        return "Grid extends outside image. Press U to undo or R to reset."
    direction = None
    for row in range(3):
        for column in range(3):
            corners = cell_corners(grid, row, column)
            area = cv2.contourArea(corners, oriented=True)
            if abs(area) < 25 or not cv2.isContourConvex(corners):
                return "Invalid or too-small cell. Press R and click again."
            if direction is None:
                direction = np.sign(area)
            if np.sign(area) != direction:
                return "Boundaries are out of order. Press R and click again."
    return None


def crop_cells(frame, grid):
    crops = []
    for row in range(3):
        for column in range(3):
            src = cell_corners(grid, row, column)
            width = max(2, round(float(np.linalg.norm(src[1] - src[0]))))
            height = max(2, round(float(np.linalg.norm(src[3] - src[0]))))
            dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
            transform = cv2.getPerspectiveTransform(src, dst)
            crops.append(cv2.warpPerspective(frame, transform, (width, height)))
    return crops


def choose_points(frame, confirmation_text="Check all 9 cells. ENTER/SPACE: confirm | U undo | R reset", window_title=None, keep_window=False):
    height, width = frame.shape[:2]
    scale = min(1, 1400 / width, 800 / height)
    preview_size = (round(width * scale), round(height * scale))
    sx, sy = preview_size[0] / width, preview_size[1] / height
    points = []
    title = window_title or "Crop grid | 12 clockwise points | U undo | R reset | Enter save | Q quit"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(PROMPTS):
            points.append([min(width - 1, x / sx), min(height - 1, y / sy)])
            print(f"Point {len(points)}: {points[-1]}", flush=True)
            if len(points) == len(PROMPTS):
                print("Đủ 12 điểm. Nhấn Enter ở terminal hoặc cửa sổ ảnh để xác nhận / chạy classification.", flush=True)

    cv2.setMouseCallback(title, on_mouse)
    try:
        while True:
            view = cv2.resize(frame, preview_size)
            for i, point in enumerate(points):
                p = (round(point[0] * sx), round(point[1] * sy))
                cv2.circle(view, p, 5, (0, 0, 255), -1)
                cv2.putText(view, str(i + 1), (p[0] + 7, p[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
            error = None
            grid = None
            if len(points) == len(PROMPTS):
                try:
                    grid = make_grid(points)
                    error = validate_grid(grid, frame.shape)
                except ValueError as exc:
                    error = str(exc)
            if grid is not None:
                for row in range(3):
                    for column in range(3):
                        corners = cell_corners(grid, row, column)
                        polygon = np.round(corners * [sx, sy]).astype(np.int32)
                        cv2.polylines(view, [polygon], True, (0, 220, 255), 1)
                        center = np.round(polygon.mean(axis=0)).astype(int)
                        cv2.putText(view, str(row * 3 + column + 1), tuple(center), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
            message = PROMPTS[len(points)] if len(points) < len(PROMPTS) else (error or confirmation_text)
            cv2.rectangle(view, (0, 0), (view.shape[1], 35), (0, 0, 0), -1)
            cv2.putText(view, message, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            cv2.imshow(title, view)
            key = read_key(20)
            if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key in (ord("u"), 8, 127) and points:
                points.pop()
            if key == ord("r"):
                points.clear()
            if key in (3, 10, 13, 32, ord("e")):
                if len(points) != len(PROMPTS):
                    print(f"Cannot confirm: selected {len(points)}/12 points. Click remaining points in the image window.", flush=True)
                elif error is not None:
                    print(f"Cannot confirm: {error}", flush=True)
                else:
                    print("Confirmed 12 points.", flush=True)
                    return points
    finally:
        if keep_window:
            cv2.setMouseCallback(title, lambda *args: None)
        else:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_dir", type=Path, help="Folder containing captured frames")
    parser.add_argument("--output-dir", type=Path, help="Default: yolo26/crop/<input folder name>")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"Folder does not exist: {args.input_dir}")
    files = sorted(p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        parser.error("No image files in input folder")
    first = cv2.imread(str(files[0]))
    if first is None:
        parser.error(f"Could not read {files[0]}")
    print("Click clockwise: TOP 1..4, RIGHT 5..7, BOTTOM 8..10, LEFT 11..12.", flush=True)
    print("Start at TOP-LEFT. Do not repeat the first corner. Total: 12 clicks.", flush=True)
    print("Internal grid lines connect opposite boundary points. Check preview before Enter.", flush=True)
    points = choose_points(first)
    if points is None:
        print("Cancelled; no crops written.")
        return
    output = args.output_dir or Path(__file__).resolve().parent / "crop" / args.input_dir.resolve().name
    # A separate directory per run prevents mixing new corners with previous crops.
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output is not empty: {output}. Choose a new --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    for i in range(1, 10):
        (output / str(i)).mkdir()
    grid = make_grid(points)
    metadata = {"input_dir": str(args.input_dir.resolve()), "reference_image": files[0].name,
                "image_size": [first.shape[1], first.shape[0]], "points": points,
                "point_order": "clockwise_perimeter_12",
                "grid": grid.tolist(), "numbering": [[1, 2, 3], [4, 5, 6], [7, 8, 9]]}
    (output / "grid.json").write_text(json.dumps(metadata, indent=2))
    processed = skipped = 0
    for path in files:
        frame = cv2.imread(str(path))
        if frame is None or frame.shape[:2] != first.shape[:2]:
            print(f"Skipping unreadable image or different resolution: {path.name}")
            skipped += 1
            continue
        for index, crop in enumerate(crop_cells(frame, grid), 1):
            destination = output / str(index) / (path.name + ".jpg")
            if not cv2.imwrite(str(destination), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f"Could not save {destination}")
        processed += 1
        if processed % 100 == 0:
            print(f"Cropped {processed}/{len(files)} frames", flush=True)
    print(f"Done: {processed} frames -> {processed * 9} crops; skipped {skipped}. Output: {output}")


if __name__ == "__main__":
    main()
