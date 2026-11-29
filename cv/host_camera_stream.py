#!/usr/bin/env python3
"""Host-side MJPEG webcam server for forwarding a Windows/macOS camera into Docker."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import sys
import threading
import time

import cv2


class _FrameBuffer:
    """Thread-safe latest-frame store with condition notification for MJPEG clients."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._stopped = False

    def update(self, jpeg_bytes: bytes) -> None:
        with self._cond:
            self._jpeg = jpeg_bytes
            self._seq += 1
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def wait_next(self, last_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int, bool]:
        with self._cond:
            if not self._stopped and self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._jpeg, self._seq, self._stopped


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, RequestHandlerClass, frame_buffer: _FrameBuffer) -> None:
        self.frame_buffer = frame_buffer
        super().__init__(server_address, RequestHandlerClass)

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        super().server_bind()


class _StreamHandler(BaseHTTPRequestHandler):
    """Serves a lightweight HTML preview at / and raw MJPEG frames at /stream.mjpg."""

    def do_GET(self) -> None:
        if self.path == "/":
            html = (
                "<!DOCTYPE html><html><body style='background:#111;color:#eee;"
                "font-family:sans-serif;text-align:center;margin:20px'>"
                "<h3>Host Camera Stream</h3>"
                "<img src='/stream.mjpg' style='max-width:95vw;border:1px solid #333'/>"
                "</body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path != "/stream.mjpg":
            self.send_response(404)
            self.end_headers()
            return

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        frame_buffer: _FrameBuffer = self.server.frame_buffer  # type: ignore[attr-defined]
        last_seq = 0
        while True:
            jpeg, seq, stopped = frame_buffer.wait_next(last_seq, timeout=1.0)
            if stopped:
                break
            if jpeg is None or seq == last_seq:
                continue
            last_seq = seq
            try:
                self.wfile.write(b"--frame\r\n")
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                break

    def log_message(self, format: str, *args: object) -> None:
        return


def open_host_camera(source: int | str) -> cv2.VideoCapture:
    """Opens a host webcam, preferring DirectShow on Windows for fast startup."""
    if isinstance(source, int) and sys.platform == "win32":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(source)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a host webcam as an MJPEG stream for Docker/ROS 2 containers."
    )
    parser.add_argument(
        "--camera",
        "-c",
        default="0",
        help="Host camera index (0, 1, ...) or video file path (default: 0).",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind address (default: 0.0.0.0 so Docker can reach host.docker.internal).",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=8081,
        help="HTTP stream port (default: 8081).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=15.0,
        help="Target capture/stream rate in Hz (default: 15.0).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=85,
        help="JPEG encoding quality 1-100 (default: 85).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    source: int | str = int(args.camera) if args.camera.isdigit() else args.camera
    cap = open_host_camera(source)
    if not cap.isOpened():
        raise SystemExit(f"Failed to open host camera source '{source}'.")

    frame_buffer = _FrameBuffer()
    server = _ReusableHTTPServer((args.host, args.port), _StreamHandler, frame_buffer)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    period = 1.0 / max(1.0, float(args.fps))
    quality = max(10, min(100, int(args.quality)))
    print(f"Streaming host camera '{source}' at http://{args.host}:{args.port}/stream.mjpg")
    print(f"Inside Docker run: python3 cv/board_state_publisher.py --camera http://host.docker.internal:{args.port}/stream.mjpg")
    print("Press Ctrl+C to stop.")

    try:
        while True:
            start = time.monotonic()
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            ok, encoded = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            )
            if ok:
                frame_buffer.update(encoded.tobytes())
            elapsed = time.monotonic() - start
            if elapsed < period:
                time.sleep(period - elapsed)
    except KeyboardInterrupt:
        print("\nStopping host camera stream.")
    finally:
        frame_buffer.stop()
        cap.release()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
