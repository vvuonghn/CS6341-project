"""Seeded random train/val split and YOLO26m classification training.

python yolo26/train.py --data yolo26/dataset --seed 42
Accepts either dataset/cls/{0,1,2} or dataset/{0,1,2}.
"""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def prepare_dataset(data, output, seed, val_ratio):
    source = data / "cls" if (data / "cls").is_dir() else data
    rng = random.Random(seed)
    seen = {}
    splits = {"train": {}, "val": {}}
    duplicates = 0
    for label in ("0", "1", "2"):
        folder = source / label
        if not folder.is_dir():
            raise ValueError(f"Missing class folder: {folder}")
        unique = []
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Identical image appears under different labels: {path}")
                duplicates += 1
                continue
            seen[digest] = label
            unique.append(path)
        if len(unique) < 2:
            raise ValueError(f"Class {label} needs at least two distinct images")
        rng.shuffle(unique)
        n_val = max(1, min(len(unique) - 1, round(len(unique) * val_ratio)))
        splits["val"][label] = unique[:n_val]
        splits["train"][label] = unique[n_val:]

    # Balance only training data, after removing exact duplicates and splitting.
    target = max(len(paths) for paths in splits["train"].values())
    manifest = {"seed": seed, "val_ratio": val_ratio, "source": str(source.resolve()),
                "split_method": "random_unique_images_per_class", "duplicates_removed": duplicates,
                "train_target_per_class": target, "counts": {}, "images": []}
    for split, classes in splits.items():
        manifest["counts"][split] = {}
        for label, originals in classes.items():
            paths = list(originals)
            if split == "train":
                paths.extend(rng.choices(originals, k=target - len(originals)))
            destination_dir = output / split / label
            destination_dir.mkdir(parents=True, exist_ok=False)
            for index, path in enumerate(paths):
                destination = destination_dir / f"{index:06d}__{path.name}"
                shutil.copy2(path, destination)
                manifest["images"].append({"split": split, "label": label,
                                           "source": str(path.resolve()),
                                           "file": str(destination.relative_to(output))})
            manifest["counts"][split][label] = {"unique": len(originals), "total": len(paths)}
    (output / "split.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=.2)
    parser.add_argument("--model", default="yolo26m-cls.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", help="Examples: 0 for CUDA, mps for Apple GPU, cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare split without downloading weights or training")
    args = parser.parse_args()
    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio must be between 0 and 1")
    name = f"cell_cls_seed{args.seed}_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run = args.project.resolve() / name
    try:
        manifest = prepare_dataset(args.data.resolve(), run / "data", args.seed, args.val_ratio)
    except ValueError as error:
        parser.error(str(error))
    print(f"Data split: {run / 'data'}", flush=True)
    print(json.dumps(manifest["counts"], indent=2), flush=True)
    print(f"Removed {manifest['duplicates_removed']} exact duplicates before split.", flush=True)
    if args.prepare_only:
        return

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
    from ultralytics import YOLO

    options = dict(data=str(run / "data"), epochs=args.epochs, imgsz=args.imgsz,
                   batch=args.batch, patience=args.patience, seed=args.seed,
                   deterministic=True, workers=args.workers, project=str(run),
                   name="train", erasing=0.0)
    if args.device is not None:
        options["device"] = args.device
    YOLO(args.model).train(**options)
    print(f"Best weights: {run / 'train' / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
