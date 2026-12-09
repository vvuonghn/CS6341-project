"""Camera, saved calibration and Gradio panel for playing with the yolo26 cell classifier.

Used by control/so101_control.py --reader yolo26. Calibrate once first:
    python yolo26/gradio_app.py --camera 0
"""

import atexit
from contextlib import contextmanager
import os
from pathlib import Path
import threading
import time

import cv2

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

import gradio as gr

from board_rules import vote
from cell_reader import CellReader, load_calibration
from gradio_app import banner, board_html, overlay
from yolo_vision import YoloVision

BURST = 5  # frames voted per detection


class FrameGrabber:
    """Keep the newest frame; no model runs here."""

    def __init__(self, capture, rotate, reopen):
        self.capture, self.rotate, self.reopen = capture, rotate, reopen
        self.lock = threading.Lock()
        self.frame, self.error = None, None
        self.running = True
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        failures = 0
        while self.running:
            ok, frame = self.capture.read()
            if not ok:
                # One bad read is normal (USB hiccup, heavy CPU). Retry, then reopen the camera.
                failures += 1
                time.sleep(0.05)
                if failures == 40:
                    print("Camera lost frames for 2 s; reopening it.", flush=True)
                    self.capture.release()
                    self.capture = self.reopen()
                    failures = 0
                    if not self.capture.isOpened():
                        self.error = RuntimeError("Camera stopped delivering frames (is another app using it?).")
                        return
                continue
            failures = 0
            self.error = None
            if self.rotate == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            with self.lock:
                self.frame = frame

    def latest(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def fresh(self, timeout=3.0):
        """Wait for a frame that arrived after this call."""
        with self.lock:
            before = self.frame
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if self.frame is not None and self.frame is not before:
                    return self.frame.copy()
            time.sleep(0.02)
        raise RuntimeError("No new camera frame. Is another app using the camera?")


def panel(vision, grabber, reader):
    def tick():
        frame = grabber.latest()
        with vision.condition:
            board, conf, seen = vision.board, list(vision.conf), vision.seen
            key, text = vision.state
            message = vision.message
        if grabber.error:  # show it, do not raise: raising prints a traceback every tick
            key, text = "bad", f"Camera problem: {grabber.error}"
        image = None if frame is None else overlay(frame, reader.grid, seen)
        note = f'<pre style="font:16px monospace;white-space:pre-wrap">{message}</pre>' if message else ""
        return image, board_html(board, conf), banner(key, text), note

    with gr.Blocks(title="Tic-tac-toe robot") as demo:
        status_box = gr.HTML()
        start_button = gr.Button("Start game (robot may move)", variant="stop")
        with gr.Row():
            live = gr.Image(label="CAMERA (marks shown = last detection)", interactive=False, type="numpy")
            with gr.Column():
                board_box = gr.HTML()
                button = gr.Button("Done drawing - detect", variant="primary")
        note_box = gr.HTML()
        start_button.click(vision.start, None, None)
        button.click(vision.press, None, None)
        gr.Timer(0.3).tick(tick, None, [live, board_box, status_box, note_box])
    return demo


@contextmanager
def open_yolo_vision(camera_index, detect_x=False, weights=None, device="cpu", port=7861,
                     width=1920, height=1080):
    """Yield a YoloVision. The panel and camera stay alive after the game until the process exits,
    so the final board and 'Game over' stay visible (closing it made the page lose connection)."""
    saved = load_calibration()
    if saved is None:
        raise RuntimeError("No calibration yet. Run: python yolo26/gradio_app.py --camera N, then Confirm.")
    points, size, rotate = saved
    def reopen():
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        return cap

    capture = cv2.VideoCapture(camera_index)
    grabber, demo = None, None

    def cleanup():
        if demo is not None:
            demo.close()
        if grabber is not None:
            grabber.running = False
        (grabber.capture if grabber is not None else capture).release()

    failed = True
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}. Check the index and camera permissions.")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        grabber = FrameGrabber(capture, rotate, reopen)
        deadline = time.time() + 5
        while grabber.latest() is None and time.time() < deadline:
            time.sleep(0.05)
        frame = grabber.latest()
        if frame is None:
            raise RuntimeError("Camera gave no frames.")
        if (frame.shape[1], frame.shape[0]) != size:
            raise RuntimeError(f"Calibration is for {size}, camera gives "
                               f"{(frame.shape[1], frame.shape[0])}. Recalibrate or change --width/--height.")
        reader = CellReader(weights, device)
        reader.set_points(points)

        def detect(cells):
            history, conf = [], [0.0] * 9
            for _ in range(BURST):
                board, conf = reader.read(grabber.fresh(), cells)
                history.append(board)
                time.sleep(0.05)
            return vote(history), conf

        vision = YoloVision(detect, detect_x)
        demo = panel(vision, grabber, reader)
        demo.launch(server_port=port, prevent_thread_lock=True, quiet=True)
        print(f"Game panel: http://127.0.0.1:{port}  (press the button after drawing your O)", flush=True)
        failed = False
    finally:
        if failed:
            cleanup()
    atexit.register(cleanup)
    yield vision
    print(f"Game finished. The panel stays at http://127.0.0.1:{port} until you press Ctrl+C.", flush=True)
