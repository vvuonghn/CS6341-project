"""Combine labeled cell crops, sampling the same random frames for all 9 cells."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, default=ROOT / "data" / "gt.json")
    parser.add_argument("--crop-dir", type=Path, default=ROOT / "crop")
    parser.add_argument("--frame-dir", type=Path, default=ROOT / "frame")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dataset")
    parser.add_argument("--frames-per-sample", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.frames_per_sample <= 0:
        parser.error("--frames-per-sample must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Output folder is not empty. Use a new --output-dir to avoid mixing datasets.")
    gt = json.loads(args.gt.read_text())
    if not isinstance(gt, dict) or not gt:
        parser.error("Ground truth must be a nonempty object")
    rng = random.Random(args.seed)
    plan = []
    selections = {}
    # Validate all sessions and plan selections before writing any files.
    for session, labels in sorted(gt.items()):
        if Path(session).name != session:
            parser.error(f"Invalid session name: {session}")
        if not isinstance(labels, dict) or set(labels) != {str(i) for i in range(1, 10)}:
            parser.error(f"{session}: expected cell labels 1..9")
        if any(type(value) is not int or value not in (0, 1, 2) for value in labels.values()):
            parser.error(f"{session}: every label must be 0, 1, or 2")
        frame_dir = args.frame_dir / session
        if not frame_dir.is_dir():
            parser.error(f"Missing frames: {frame_dir}")
        # Use only remaining original frames, excluding deleted overexposed frames.
        originals = sorted(p.name for p in frame_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        complete = []
        for name in originals:
            if all((args.crop_dir / session / str(cell) / (name + ".jpg")).is_file() for cell in range(1, 10)):
                complete.append(name)
        if len(complete) < args.frames_per_sample:
            parser.error(f"{session}: only {len(complete)} frames have all 9 crops; need {args.frames_per_sample}")
        selected = sorted(rng.sample(complete, args.frames_per_sample))
        selections[session] = {"available_complete_frames": len(complete), "selected_frames": selected}
        for name in selected:
            for cell in range(1, 10):
                label = labels[str(cell)]
                source = args.crop_dir / session / str(cell) / (name + ".jpg")
                destination = Path("cls") / str(label) / f"{session}__{name}__cell_{cell}.jpg"
                plan.append({"session": session, "frame": name, "cell": cell, "label": label,
                             "source": str(source.resolve()), "file": str(destination)})

    for label in range(3):
        (args.output_dir / "cls" / str(label)).mkdir(parents=True, exist_ok=True)
    for entry in plan:
        shutil.copy2(entry["source"], args.output_dir / entry["file"])
    counts = dict(sorted(Counter(str(entry["label"]) for entry in plan).items()))
    manifest = {"seed": args.seed, "frames_per_sample": args.frames_per_sample,
                "ground_truth": gt, "sessions": selections, "class_counts": counts,
                "total_images": len(plan), "images": plan}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for session, selection in selections.items():
        print(f"{session}: {len(selection['selected_frames'])} frames -> {len(selection['selected_frames']) * 9} cells")
    print(f"Class counts: {counts}")
    print(f"Total: {len(plan)} images. Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
