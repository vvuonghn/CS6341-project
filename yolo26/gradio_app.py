"""Gradio viewer: camera, 3x3 board (X black, O blue, empty white), robot/your-turn banner.

python yolo26/gradio_app.py --camera 0
Start with calibration: click the 12 border points, confirm, then the game view opens.
The banner is inferred from the board (robot plays X first): equal X and O = robot
drawing, one more X than O = your turn. It does not talk to the robot process.
"""

import argparse
import os
from pathlib import Path
import threading
import time
from collections import deque

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

import gradio as gr

from board_rules import status, vote
from cell_reader import CellReader, load_calibration, save_calibration
from crop import PROMPTS, cell_corners, make_grid, validate_grid

LIVE_TEXT = "Live camera. Press **Capture frame (freeze)**, then click the 12 points."
COLORS = {"robot": "#e67e22", "human": "#27ae60", "over": "#2c3e50", "bad": "#c0392b", "wait": "#7f8c8d", "ready": "#2980b9"}


class Camera:
    """Grab frames and classify cells in a background thread."""

    def __init__(self, index, width, height, reader, window=5, rotate=0):
        self.capture = cv2.VideoCapture(index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.reader, self.lock, self.rotate = reader, threading.Lock(), rotate
        self.frame, self.board, self.conf = None, None, [0.0] * 9
        self.history = deque(maxlen=window)
        self.running = False
        self.error = None

    def start(self):
        self.running = True
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        try:
            while self.running:
                ok, frame = self.capture.read()
                if not ok:
                    raise RuntimeError("Camera stopped delivering frames.")
                if self.rotate == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                with self.lock:
                    self.frame = frame
                if self.reader.grid is not None:
                    board, conf = self.reader.read(frame)
                    with self.lock:
                        self.history.append(board)
                        self.board, self.conf = vote(list(self.history)), conf
                else:
                    time.sleep(0.03)
        except Exception as error:
            self.error = error

    def snapshot(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def state(self):
        with self.lock:
            return self.frame, self.board, list(self.conf)

    def reset_vote(self):
        with self.lock:
            self.history.clear()
            self.board = None


def rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def overlay(frame, grid, board):
    image = frame.copy()
    for row in range(3):
        for column in range(3):
            polygon = np.round(cell_corners(grid, row, column)).astype(np.int32)
            cv2.polylines(image, [polygon], True, (0, 200, 0), 2)
            mark = board[row * 3 + column] if board else "."
            if mark != ".":
                color = (255, 80, 0) if mark == "O" else (0, 0, 0)  # BGR: blue / black
                center = polygon.mean(axis=0).astype(int)
                cv2.putText(image, mark, (center[0] - 18, center[1] + 18), cv2.FONT_HERSHEY_SIMPLEX,
                            1.6, (255, 255, 255), 6, cv2.LINE_AA)
                cv2.putText(image, mark, (center[0] - 18, center[1] + 18), cv2.FONT_HERSHEY_SIMPLEX,
                            1.6, color, 3, cv2.LINE_AA)
    return rgb(image)


def board_html(board, conf):
    cells = []
    for i in range(9):
        mark = board[i] if board else "."
        color = {"X": "#000", "O": "#1d6fe0", ".": "#fff"}[mark]
        text = mark if mark != "." else "&nbsp;"
        tip = f"{conf[i]:.0%}" if board else ""
        cells.append(f'<div title="{tip}" style="background:#fff;border:3px solid #333;color:{color};'
                     f'font:700 64px/100px sans-serif;text-align:center;height:100px">{text}</div>')
    return ('<div style="display:grid;grid-template-columns:repeat(3,100px);gap:0;width:300px;margin:auto">'
            + "".join(cells) + "</div>")


def banner(key, text):
    return (f'<div style="background:{COLORS[key]};color:#fff;font:700 28px sans-serif;'
            f'text-align:center;padding:14px;border-radius:8px">{text}</div>')


def build(camera, reader, rotate):
    points, snap = [], {"frame": None}

    def calib_image():
        frame = snap["frame"]
        if frame is None:
            return gr.update()  # live preview keeps running
        image = frame.copy()
        for n, (x, y) in enumerate(points, 1):
            cv2.circle(image, (int(x), int(y)), 7, (0, 0, 255), -1)
            cv2.putText(image, str(n), (int(x) + 9, int(y) - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        if len(points) == 12:
            try:
                grid = make_grid(points)
                for row in range(3):
                    for column in range(3):
                        cv2.polylines(image, [np.round(cell_corners(grid, row, column)).astype(np.int32)],
                                      True, (0, 200, 0), 2)
            except ValueError:
                pass
        return rgb(image)

    def prompt():
        if snap["frame"] is None:
            return LIVE_TEXT
        if len(points) < 12:
            return f"Click point **{PROMPTS[len(points)]}**"
        grid = make_grid(points)
        problem = validate_grid(grid, snap["frame"].shape)
        return f"**{problem}**" if problem else "12 points set. Check the green cells, then **Confirm**."

    def capture():
        points.clear()
        snap["frame"] = camera.snapshot()
        return calib_image(), prompt()

    def click(event: gr.SelectData):
        if snap["frame"] is not None and len(points) < 12:
            points.append((float(event.index[0]), float(event.index[1])))
        return calib_image(), prompt()

    def live_again():
        points.clear()
        snap["frame"] = None
        return gr.update(), LIVE_TEXT

    def live_tick():
        """Calibration page shows the live camera until a frame is frozen."""
        if snap["frame"] is not None:
            return gr.update()
        frame = camera.snapshot()
        return gr.update() if frame is None else rgb(frame)

    def undo():
        if points:
            points.pop()
        return calib_image(), prompt()

    def reset():
        points.clear()
        return calib_image(), prompt()

    def start_game(new_points, size):
        reader.set_points(new_points)
        camera.reset_vote()
        return gr.update(visible=False), gr.update(visible=True)

    def confirm():
        frame = snap["frame"]
        if frame is None or len(points) != 12:
            raise gr.Error("Capture a frame and click all 12 points first.")
        problem = validate_grid(make_grid(points), frame.shape)
        if problem:
            raise gr.Error(problem)
        size = (frame.shape[1], frame.shape[0])
        save_calibration(points, size, rotate)
        return start_game(points, size)

    def use_saved():
        saved = load_calibration()
        frame = camera.snapshot()
        if saved is None:
            raise gr.Error("No saved calibration yet.")
        if frame is None or (frame.shape[1], frame.shape[0]) != saved[1] or saved[2] != rotate:
            raise gr.Error(f"Saved calibration is for size {saved[1]}, rotate {saved[2]}; this run differs.")
        return start_game(saved[0], saved[1])

    def recalibrate():
        points.clear()
        snap["frame"] = None
        reader.grid = None
        return gr.update(visible=True), gr.update(visible=False), gr.update(), LIVE_TEXT

    def tick():
        frame, board, conf = camera.state()
        if camera.error:
            raise gr.Error(str(camera.error))
        if frame is None or reader.grid is None:
            return None, board_html(None, conf), banner("wait", "Waiting for camera")
        if board is None:
            return overlay(frame, reader.grid, None), board_html(None, conf), banner("wait", "Reading board...")
        key, text = status(board)
        return overlay(frame, reader.grid, board), board_html(board, conf), banner(key, text)

    with gr.Blocks(title="Tic-tac-toe robot") as demo:
        with gr.Column(visible=True) as calibration:
            gr.Markdown("## Calibration - click the 12 border points (clockwise from top-left)")
            text = gr.Markdown(LIVE_TEXT)
            image = gr.Image(label="Click here", interactive=False, type="numpy")
            with gr.Row():
                capture_button = gr.Button("Capture frame (freeze)")
                live_button = gr.Button("Live again")
                undo_button = gr.Button("Undo")
                reset_button = gr.Button("Reset")
                confirm_button = gr.Button("Confirm", variant="primary")
                saved_button = gr.Button("Use saved calibration")
        with gr.Column(visible=False) as game:
            status_box = gr.HTML()
            with gr.Row():
                live = gr.Image(label="CAMERA", interactive=False, type="numpy")
                board_box = gr.HTML()
            recalibrate_button = gr.Button("Recalibrate")

        capture_button.click(capture, None, [image, text])
        live_button.click(live_again, None, [image, text])
        gr.Timer(0.3).tick(live_tick, None, [image])
        image.select(click, None, [image, text])
        undo_button.click(undo, None, [image, text])
        reset_button.click(reset, None, [image, text])
        confirm_button.click(confirm, None, [calibration, game])
        saved_button.click(use_saved, None, [calibration, game])
        recalibrate_button.click(recalibrate, None, [calibration, game, image, text])
        gr.Timer(0.3).tick(tick, None, [live, board_box, status_box])
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--rotate", type=int, choices=(0, 180), default=180,
                        help="180 matches control/camera_game.py (paper squares read 1..9)")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cpu", help="cpu, mps or CUDA device")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    reader = CellReader(args.weights, args.device)
    print(f"Classes: {reader.model.names} -> {reader.chars}", flush=True)
    camera = Camera(args.camera, args.width, args.height, reader, rotate=args.rotate)
    camera.start()
    build(camera, reader, args.rotate).launch(server_port=args.port)


if __name__ == "__main__":
    main()
