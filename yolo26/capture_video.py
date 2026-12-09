"""Capture webcam frames for cell training.

Run: python yolo26/capture_video.py --camera 0
Frames are saved in yolo26/frame/<run_time>/. Q/Esc: quit, Space: pause/resume.
"""

import argparse
from datetime import datetime
from pathlib import Path
import time

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--interval", type=float, default=0,
                        help="Seconds between saved frames; default 0 saves every captured frame")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after this many saved frames; default 0 means unlimited")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "frame")
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("Width and height must be positive")
    if args.interval < 0 or args.max_frames < 0:
        parser.error("Interval and max-frames cannot be negative")

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. Check camera index and permissions.")

    title = "Capture data | Q/Esc: quit | Space: pause/resume"
    saved = 0
    paused = False
    last_saved = None
    session = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session_dir = args.output_dir / session
    try:
        session_dir.mkdir(parents=True, exist_ok=False)
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1100, 700)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        print(f"Saving original frames to: {session_dir.resolve()}", flush=True)
        print("Q/Esc: quit | Space: pause/resume", flush=True)
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera stopped delivering frames")
            height, width = frame.shape[:2]
            now = time.monotonic()
            if not paused and (last_saved is None or now - last_saved >= args.interval):
                path = session_dir / f"{saved:06d}.jpg"
                if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise RuntimeError(f"Could not write frame: {path}")
                saved += 1
                last_saved = now
                if saved == 1:
                    print(f"Actual camera frame: {width}x{height}", flush=True)
                if saved % 100 == 0:
                    print(f"Saved {saved} frames", flush=True)
                if args.max_frames and saved >= args.max_frames:
                    break

            preview = frame.copy()
            state = "PAUSED" if paused else "RECORDING"
            color = (0, 200, 255) if paused else (0, 255, 0)
            cv2.putText(preview, f"{state} | Saved: {saved} | {width}x{height}",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, color, 2)
            cv2.imshow(title, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        cv2.destroyAllWindows()
        print(f"Finished. Saved {saved} frames in {session_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
