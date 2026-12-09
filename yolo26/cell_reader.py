"""Read the 9 cells with the trained YOLO26 classifier using a fixed 12-point grid."""

import json
from pathlib import Path

import numpy as np

from board_rules import label_char
from crop import crop_cells, make_grid

ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / "calibration.json"


def latest_weights():
    found = list((ROOT / "runs").glob("**/weights/best.pt"))
    if not found:
        raise FileNotFoundError("No best.pt under yolo26/runs. Pass --weights.")
    return max(found, key=lambda p: p.stat().st_mtime_ns)


def save_calibration(points, size, rotate):
    CALIBRATION.write_text(json.dumps({"points": [list(map(float, p)) for p in points],
                                       "image_size": list(size), "rotate": rotate}, indent=2))


def load_calibration():
    if not CALIBRATION.is_file():
        return None
    data = json.loads(CALIBRATION.read_text())
    return data["points"], tuple(data["image_size"]), data.get("rotate", 0)


class CellReader:
    def __init__(self, weights=None, device="cpu", imgsz=224):
        from ultralytics import YOLO
        self.model = YOLO(str(weights or latest_weights()))
        if self.model.task != "classify":
            raise ValueError("Weights must be a classification (-cls) model")
        self.device, self.imgsz = device, imgsz
        self.chars = {i: label_char(n) for i, n in self.model.names.items()}
        self.grid = None

    def set_points(self, points):
        self.grid = make_grid(points)

    def read(self, frame, only=None):
        """Return (9-char board, 9 confidences). Cells not in `only` are skipped: '.' and 0.0."""
        indexes = list(range(9)) if only is None else list(only)
        crops = crop_cells(frame, self.grid)
        board, conf = ["."] * 9, [0.0] * 9
        if indexes:
            results = self.model.predict([crops[i] for i in indexes], imgsz=self.imgsz,
                                         device=self.device, verbose=False)
            for i, r in zip(indexes, results):
                board[i], conf[i] = self.chars[int(r.probs.top1)], float(r.probs.top1conf)
        return "".join(board), conf
