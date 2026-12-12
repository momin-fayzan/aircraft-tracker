"""Run one pretrained detector on the labeled frames and save its airplane boxes.

Usage:
    python predict.py dfine|yolo|gdino [--tile 1280] [--device mps|cpu|cuda] [--frames N]

Every model gets the same overlapping tiles of each frame. Output goes to
predictions/<model>.json (or <model>_<tile>.json), in the format score.py reads.
Nothing here looks at the labels.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # detectors.py and tiling.py are one folder up

from detectors import DETECTORS, load
from tiling import DEFAULT_TILE, detect_frame

FRAMES = HERE / "ground_truth" / "frames"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=DETECTORS)
    parser.add_argument("--tile", type=int, default=DEFAULT_TILE)
    parser.add_argument("--device", help="default: the fastest available")
    parser.add_argument("--frames", type=int, help="only the first N frames, for a quick test")
    args = parser.parse_args()

    detect = load(args.model, args.device)
    paths = sorted(FRAMES.glob("*.jpg"))[:args.frames]
    results, seconds = {}, []
    for n, path in enumerate(paths, 1):
        image = cv2.imread(str(path))
        t = time.time()
        results[path.name] = detect_frame(image, detect, args.tile)
        seconds.append(time.time() - t)
        print(f"{n}/{len(paths)} {path.name}: {len(results[path.name])} boxes, {seconds[-1]:.1f}s", flush=True)

    name = args.model + (f"_{args.tile}" if args.tile != DEFAULT_TILE else "")
    name += f"_first{args.frames}" if args.frames else ""
    out = HERE / "predictions" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results))
    print(f"saved {out}, average {sum(seconds) / len(seconds):.2f}s per frame")


if __name__ == "__main__":
    main()
