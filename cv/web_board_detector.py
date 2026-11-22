"""WSL-friendly Tic-Tac-Toe board detector streaming multi-stage CV pipeline to browser."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import signal
import socket
import sys
import threading
import time
import cv2
import numpy as np
from simple_board_detector import SimpleBoardDetector, open_capture_device

# Shared frame buffer and board state
latest_jpeg: bytes | None = None
latest_observed_str: str = "Searching..."
latest_current_str: str = "Searching..."
buffer_lock = threading.Lock()
http_server: "ReusableHTTPServer | None" = None


def shutdown_all() -> None:
    """Terminates server, closes sockets, and exits immediately."""
    global http_server
    print("\nStopping detector stream and releasing port 8080...")
    if http_server is not None:
        try:
            http_server.shutdown()
            http_server.server_close()
        except Exception:
            pass
    os._exit(0)


class MJPEGHandler(BaseHTTPRequestHandler):
    """Streams MJPEG frames to any standard web browser."""

    def do_GET(self) -> None:
        global latest_jpeg, latest_observed_str, latest_current_str

        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            with buffer_lock:
                obs = latest_observed_str
                cur = latest_current_str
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
                        .state-badge {{ display: inline-block; margin-top: 12px; padding: 8px 18px; background: #222; border: 1px solid #444; border-radius: 6px; font-family: monospace; font-size: 1.1rem; color: #eee; }}
                        .state-badge span.val {{ color: #00e676; font-weight: bold; }}
                    </style>
                </head>
                <body>
                    <h2>Computer Vision Pipeline: 6 Processing Stages</h2>
                    <p>Live stream from WSL displaying Preprocessing, Edge Extraction, Rectified 3x3 Grid, and Board State Recognition.</p>
                    <div class="stream-container">
                        <img src="/stream.mjpg" />
                    </div>
                    <div>
                        <div class="state-badge">
                            Observed: <span class="val">{obs}</span> &nbsp;&nbsp;|&nbsp;&nbsp; Current: <span class="val">{cur}</span>
                        </div>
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

            while True:
                with buffer_lock:
                    frame_bytes = latest_jpeg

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

                time.sleep(0.066)  # ~15 FPS to reduce compute overhead
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        """Suppresses noisy standard HTTP request logging."""
        return


class ReusableHTTPServer(ThreadingHTTPServer):
    """Allows immediate address reuse and handles connections concurrently."""

    allow_reuse_address = True
    daemon_threads = True

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        super().server_bind()


def get_available_port(preferred_port: int = 8080, max_attempts: int = 20) -> int:
    """Finds preferred_port or searches sequentially for the next free port."""
    for port in range(preferred_port, preferred_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    return preferred_port


def run_server(port: int = 8080) -> None:
    """Runs HTTP server daemon."""
    global http_server
    http_server = ReusableHTTPServer(("0.0.0.0", port), MJPEGHandler)
    http_server.serve_forever()


def main() -> None:
    """Captures video, computes CV pipeline stages, and updates stream buffer."""
    global latest_jpeg

    # Register OS signals for instant shutdown on Ctrl+C
    signal.signal(signal.SIGINT, lambda s, f: shutdown_all())
    signal.signal(signal.SIGTERM, lambda s, f: shutdown_all())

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

    args = parser.parse_args()
    preferred_port = args.legacy_port if args.legacy_port is not None else args.port
    camera_source: int | str = (
        int(args.camera) if args.camera.isdigit() else args.camera
    )

    active_port = get_available_port(preferred_port)
    if active_port != preferred_port:
        print(f"\n[NOTICE] Port {preferred_port} is busy. Automatically falling back to port {active_port}.")

    # Start MJPEG HTTP server in background thread
    server_thread = threading.Thread(target=run_server, args=(active_port,), daemon=True)
    server_thread.start()
    print("==========================================================")
    print("Multi-Stage Pipeline Dashboard running at:")
    print(f"👉 http://localhost:{active_port}")
    print(f"📹 Camera Source: {camera_source}")
    print("==========================================================")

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

            with buffer_lock:
                latest_observed_str = stages.observed_state
                latest_current_str = stages.current_state

            # Combine stages into a 2x3 labeled dashboard image
            dashboard_img = SimpleBoardDetector.create_pipeline_dashboard(stages)

            # Compress dashboard to JPEG for browser streaming
            success, encoded_img = cv2.imencode(
                ".jpg", dashboard_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )
            if success:
                with buffer_lock:
                    latest_jpeg = encoded_img.tobytes()

            time.sleep(0.066)  # Limit loop to ~15 FPS to conserve CPU

    except KeyboardInterrupt:
        pass
    finally:
        if cap.isOpened():
            cap.release()
        shutdown_all()


if __name__ == "__main__":
    main()
