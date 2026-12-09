"""Select a 12-point grid per session, classify frame 000015, then view next session.

python yolo26/inference_sample.py
N: next session. R: select corners again. Q/Esc: quit.
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from crop import choose_points, make_grid, crop_cells, read_key

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))


def classify(model, frame, points, imgsz=224, device="cpu"):
    grid = make_grid(points)
    cells = crop_cells(frame, grid)
    results = model.predict(cells, imgsz=imgsz, device=device, verbose=False)
    predictions = []
    for index, result in enumerate(results, 1):
        if result.probs is None:
            raise ValueError("Load a classification model (-cls), not a detection model")
        label = str(result.names[result.probs.top1])
        predictions.append({"cell": index, "label": label,
                            "confidence": float(result.probs.top1conf),
                            "probabilities": {str(result.names[i]): float(value)
                                              for i, value in enumerate(result.probs.data.cpu().tolist())}})
    return grid, cells, predictions


def visualize(frame, grid, cells, predictions, session, truth):
    image = frame.copy()
    tiles = []
    correct = 0
    for record, cell in zip(predictions, cells):
        index = record["cell"]
        expected = truth.get(str(index))
        matches = expected is not None and record["label"] == str(expected)
        correct += int(matches)
        color = (0, 200, 0) if expected is None or matches else (0, 0, 255)
        text = f'{index}: {record["label"]} {record["confidence"]:.0%}'
        tile = np.full((200, 200, 3), 32, dtype=np.uint8)
        scale = min(190 / cell.shape[1], 145 / cell.shape[0])
        resized = cv2.resize(cell, None, fx=scale, fy=scale)
        h, w = resized.shape[:2]
        tile[5:5+h, (200-w)//2:(200-w)//2+w] = resized
        cv2.putText(tile, text, (6, 172), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1)
        if expected is not None:
            cv2.putText(tile, f"GT: {expected}", (6, 192), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        tiles.append(tile)
    panel = cv2.vconcat([cv2.hconcat(tiles[r:r+3]) for r in (0, 3, 6)])
    left = np.zeros((600, 900, 3), dtype=np.uint8)
    scale = min(900 / image.shape[1], 600 / image.shape[0])
    resized = cv2.resize(image, None, fx=scale, fy=scale)
    h, w = resized.shape[:2]
    left[(600-h)//2:(600-h)//2+h, (900-w)//2:(900-w)//2+w] = resized
    board = cv2.hconcat([left, panel])
    output = cv2.copyMakeBorder(board, 55, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    score = f" | GT correct {correct}/9" if len(truth) == 9 else ""
    cv2.putText(output, session + score, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
    cv2.putText(output, "N: next sample | R: reselect 12 points | Q/Esc: quit",
                (12, 46), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frame-dir", type=Path, default=ROOT / "frame")
    parser.add_argument("--frame", type=int, default=15, help="Frame filename number: 15 means 000015.jpg")
    parser.add_argument("--weights", type=Path, help="Default: latest best.pt under yolo26/runs")
    parser.add_argument("--device", default="cpu", help="cpu, mps, or CUDA device such as 0")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--gt", type=Path, default=ROOT / "data" / "gt.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "inference_samples")
    args = parser.parse_args()
    if not args.frame_dir.is_dir():
        parser.error(f"Missing frame folder: {args.frame_dir}")
    weights = args.weights
    if weights is None:
        candidates = list((ROOT / "runs").glob("**/weights/best.pt"))
        if not candidates:
            parser.error("No trained weights found. Pass --weights path/to/best.pt")
        weights = max(candidates, key=lambda p: p.stat().st_mtime_ns)
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != "classify":
        parser.error("Weights must be a classification model")
    gt = json.loads(args.gt.read_text()) if args.gt.is_file() else {}
    sessions = sorted(p for p in args.frame_dir.iterdir() if p.is_dir())
    print(f"Weights: {weights.resolve()}", flush=True)
    print(f"Classes: {model.names}", flush=True)
    try:
        for position, session in enumerate(sessions, 1):
            path = session / f"{args.frame:06d}.jpg"
            frame = cv2.imread(str(path)) if path.is_file() else None
            if frame is None:
                print(f"Skipping {session.name}: cannot read {path.name}")
                continue
            print(f"\nSample {position}/{len(sessions)}: {session.name} / {path.name}", flush=True)
            title = f"[{position}/{len(sessions)}] {session.name} | Select / Result"
            while True:
                points = choose_points(frame,
                    confirmation_text="DU 12 DIEM - NHAN ENTER DE CLASSIFICATION | U undo | R reset",
                    window_title=title, keep_window=True)
                if points is None:
                    return
                print("Đủ 12 điểm. Đang chạy classification...", flush=True)
                waiting = cv2.resize(frame, (1000, round(frame.shape[0] * 1000 / frame.shape[1])))
                cv2.rectangle(waiting, (0, 0), (waiting.shape[1], 45), (0, 0, 0), -1)
                cv2.putText(waiting, "Running classification... Please wait", (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, .75, (0, 255, 255), 2)
                cv2.imshow(title, waiting)
                cv2.waitKey(30)
                print("Running model on 9 cells...", flush=True)
                grid, cells, predictions = classify(model, frame, points, args.imgsz, args.device)
                visual = visualize(frame, grid, cells, predictions, session.name, gt.get(session.name, {}))
                args.output_dir.mkdir(parents=True, exist_ok=True)
                output = args.output_dir / f"{session.name}.jpg"
                if not cv2.imwrite(str(output), visual):
                    raise RuntimeError(f"Could not write visualization to {output}")
                print(" | ".join(f'{p["cell"]}: {p["label"]} ({p["confidence"]:.0%})' for p in predictions), flush=True)
                print(f"Result displayed. Press N for next sample, R to reselect. Saved: {output}", flush=True)
                display_scale = min(1, 1400 / visual.shape[1], 800 / visual.shape[0])
                cv2.imshow(title, cv2.resize(visual, None, fx=display_scale, fy=display_scale))
                while True:
                    key = read_key(30)
                    if key in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        return
                    if key in (ord("n"), ord("r")):
                        break
                cv2.destroyAllWindows()
                if key != ord("r"):
                    break
        print("Finished all samples.")
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
