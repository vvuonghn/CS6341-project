"""WSL-friendly Tic-Tac-Toe board detector streaming multi-stage CV pipeline to browser."""

import argparse
from contextlib import contextmanager
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import signal
import threading
import time
import cv2
import numpy as np
from simple_board_detector import SimpleBoardDetector, open_capture_device

class MJPEGHandler(BaseHTTPRequestHandler):
    """Streams MJPEG frames to any standard web browser."""

    def do_GET(self) -> None:
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            html = f"""
            <!DOCTYPE html>
            <html>
                <head>
                    <title>CV Pipeline Stages - Tic-Tac-Toe</title>
                    <style>
                        body {{ background: #141414; color: #eee; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 15px; text-align: center; }}
                        h2 {{ margin: 8px 0; font-size: 1.4rem; color: #00e676; }}
                        p {{ margin: 4px 0 16px 0; color: #aaa; font-size: 0.9rem; }}
                        .stream-container {{ display: inline-block; box-shadow: 0 4px 24px rgba(0,0,0,0.6); border-radius: 8px; overflow: hidden; border: 1px solid #333; }}
                        img {{ display: block; max-width: 95vw; height: auto; }}
                    </style>
                </head>
                <body>
                    <h2>Computer Vision Pipeline: 6 Processing Stages</h2>
                    <p>Live camera feed displaying Preprocessing, Edge Extraction, Rectified 3x3 Grid, and Board State Recognition.</p>
                    <div class="stream-container">
                        <img src="/stream.mjpg" />
                    </div>
                </body>
            </html>
            """
            self.wfile.write(html.encode("utf-8"))

        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()

        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.end_headers()

            while not self.server.stopped.is_set():
                with self.server.frame_lock:
                    frame_bytes = self.server.latest_jpeg

                if frame_bytes is not None:
                    try:
                        self.wfile.write(b"--frame\r\n")
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(frame_bytes)))
                        self.end_headers()
                        self.wfile.write(frame_bytes)
                        self.wfile.write(b"\r\n")
                    except (
                        BrokenPipeError,
                        ConnectionResetError,
                        ConnectionAbortedError,
                        OSError,
                    ):
                        break

                self.server.stopped.wait(0.066)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        """Suppresses noisy standard HTTP request logging."""
        return


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address):
        self.frame_lock = threading.Lock()
        self.latest_jpeg = None
        self.stopped = threading.Event()
        super().__init__(address, MJPEGHandler)

    def publish(self, stages):
        image = SimpleBoardDetector.create_pipeline_dashboard(stages)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.frame_lock:
                self.latest_jpeg = jpeg.tobytes()


@contextmanager
def serve_dashboard(host="127.0.0.1", port=8080):
    for candidate in range(port, min(port + 20, 65536)):
        try:
            server = DashboardServer((host, candidate))
            break
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
    else:
        raise OSError(f"No free dashboard port starting at {port}")
    with server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            print(f"Camera dashboard: http://localhost:{server.server_port}", flush=True)
            yield server
        finally:
            server.stopped.set()
            server.shutdown()
            worker.join()


def main() -> None:
    """Captures video, computes CV pipeline stages, and updates stream buffer."""
    parser = argparse.ArgumentParser(
        description="WSL-friendly Tic-Tac-Toe detector streaming CV pipeline to browser."
    )
    parser.add_argument(
        "legacy_port",
        nargs="?",
        type=int,
        default=None,
        help="Optional positional HTTP port for backward compatibility",
    )
    parser.add_argument(
        "--camera",
        "-c",
        default="0",
        help="Camera device index (0, 1, 2), video file path, or stream URL (default: 0)",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8080,
        help="HTTP web server port (default: 8080)",
    )

    parser.add_argument("--host", default="0.0.0.0", help="Address for the dashboard to listen on")
    args = parser.parse_args()
    preferred_port = args.legacy_port if args.legacy_port is not None else args.port
    camera_source: int | str = (
        int(args.camera) if args.camera.isdigit() else args.camera
    )

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    print(f"Camera source: {camera_source}", flush=True)
    with serve_dashboard(args.host, preferred_port) as dashboard:
        stream_camera(camera_source, dashboard)


def stream_camera(camera_source, dashboard):
    detector = SimpleBoardDetector()
    cap, opened = open_capture_device(camera_source)

    if not opened:
        print(
            f"\n[WARNING] Camera source '{camera_source}' not found.\n"
            "If using a USB webcam in WSL, attach it from Windows PowerShell using 'usbipd'.\n"
            "Generating synthetic board feed for testing...\n"
        )

    synthetic_angle = 0
    frame_count = 0
    try:
        while True:
            if cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.1)
                    continue
            else:
                frame_count += 1
                # Fallback: synthetic moving tilted board with hand-drawn marks
                # Simulates a transient 1-frame flicker every 35 frames to demonstrate temporal filtering
                frame = np.ones((480, 640, 3), dtype=np.uint8) * 240
                center_x = int(320 + 35 * np.sin(np.radians(synthetic_angle)))
                synthetic_angle = (synthetic_angle + 2) % 360

                # Tilted square paper
                M = cv2.getRotationMatrix2D((center_x, 240), 12, 1.0)
                canvas = np.zeros((480, 640), dtype=np.uint8)
                cv2.rectangle(canvas, (center_x - 130, 110), (center_x + 130, 370), 255, -1)
                # Draw drawn grid inside paper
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

            # Compute all 6 pipeline stages
            board, stages = detector.detect_with_stages(frame)

            # Print observed and current state directly to console output
            print(
                f"Observed: {stages.observed_state} | Current: {stages.current_state}",
                flush=True,
            )

            dashboard.publish(stages)

            time.sleep(0.066)  # Limit loop to ~15 FPS to conserve CPU

    except KeyboardInterrupt:
        pass
    finally:
        if cap.isOpened():
            cap.release()



if __name__ == "__main__":
    main()
