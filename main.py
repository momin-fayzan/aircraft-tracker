"""Draw boxes around the aircraft in a video.

Usage:
    python main.py video.mp4 --output output.mp4
    python main.py video.mp4 --output clip.mp4 --seconds 10    # quick test
    python main.py video.mp4 --output output.mp4 --reuse       # redo tracking and drawing only

The video is read twice: once to detect aircraft on some of its frames, and once
to draw the tracked boxes on all of them. Detected boxes are saved next to the
output as <output>.boxes.json.
"""

import argparse
import json
import time
from pathlib import Path

import cv2

from detectors import DETECTORS, load
from tiling import DEFAULT_TILE, detect_frame
from tracker import track

DETECTIONS_PER_SECOND = 4
COLOR = (0, 0, 255)  # red, in OpenCV's blue-green-red order


# ---- reading ----
def open_video(path):
    """Open a video and return it with its frames per second."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise SystemExit(f"Could not open {path}")
    return cap, fps


def read_frames(path, limit=None, every=1):
    """Yield (frame number, image) for every Nth frame, reading from start to finish.

    Image is None for the frames in between, which are skipped without decoding.
    """
    cap, _ = open_video(path)
    n = 0
    while (limit is None or n < limit) and cap.grab():
        image = None
        if n % every == 0:
            ok, image = cap.retrieve()
            if not ok:
                raise SystemExit(f"Could not read frame {n} of {path}")
        yield n, image
        n += 1
    cap.release()


# ---- detecting ----
def detect_video(path, detect, every, limit=None):
    """Run the detector on every Nth frame. Returns ({frame: boxes}, number of frames read)."""
    detections, total, start = {}, 0, time.time()
    for n, image in read_frames(path, limit, every):
        total = n + 1
        if image is not None:
            detections[n] = detect_frame(image, detect)
            print(f"frame {n}: {len(detections[n])} possible boxes, "
                  f"{(time.time() - start) / len(detections):.1f}s per detected frame", flush=True)
    if not total:
        raise SystemExit(f"No frames in {path}")
    return detections, total


def save_boxes(path, settings, detections, total):
    path.write_text(json.dumps({"settings": settings, "total_frames": total, "detections": detections}))


def load_boxes(path, settings):
    """Saved boxes, refused if they came from a different video, model or setting."""
    if not path.exists():
        raise SystemExit(f"--reuse: {path} does not exist")
    data = json.loads(path.read_text())
    if data["settings"] != settings:
        raise SystemExit(f"--reuse: {path} was made with different settings:\n"
                         f"  saved: {data['settings']}\n  now:   {settings}")
    return {int(n): boxes for n, boxes in data["detections"].items()}, data["total_frames"]


# ---- writing ----
def draw(image, planes, scale):
    """Draw one frame's boxes, whose coordinates are in full-size pixels."""
    for p in planes:
        x1, y1, x2, y2 = (round(v * scale) for v in p["box"])
        cv2.rectangle(image, (x1, y1), (x2, y2), COLOR, 2)
        cv2.putText(image, str(p["id"]), (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1)


def open_writer(path, fps, size):
    """Open the output video with the first codec this computer supports."""
    codecs = ("avc1", "mp4v") if size[0] <= 4096 else ("hvc1", "mp4v")  # H.264 is limited to 4096 wide
    for codec in codecs:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise SystemExit(f"Could not write {path}: none of {codecs} is available")


def write_video(source, path, planes, fps, total, scale):
    """Draw the tracked boxes on every frame and write the result."""
    writer = None
    for n, image in read_frames(source, total):
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        if scale != 1:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        writer = writer or open_writer(path, fps, size)
        draw(image, planes[n], scale)
        writer.write(image)
    writer.release()

    cap, _ = open_video(path)  # writing can fail without an error, so check the result
    written = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if written != total:
        raise SystemExit(f"{path} has {written} frames instead of {total}")


# ---- running it all ----
def main():
    parser = argparse.ArgumentParser(description="Draw boxes around the aircraft in a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output.mp4"))
    parser.add_argument("--model", choices=DETECTORS, default="dfine")
    parser.add_argument("--device", help="cuda, mps or cpu (default: the fastest available)")
    parser.add_argument("--every", type=int, help="detect on every Nth frame (default: 4 times a second)")
    parser.add_argument("--seconds", type=float, help="only the first N seconds")
    parser.add_argument("--full-size", action="store_true", help="write the video at full size, not half")
    parser.add_argument("--reuse", action="store_true", help="use the saved boxes instead of detecting again")
    args = parser.parse_args()
    if args.output.resolve() == args.video.resolve():
        raise SystemExit("The output would overwrite the input video")

    cap, fps = open_video(args.video)
    cap.release()
    every = args.every or max(1, round(fps / DETECTIONS_PER_SECOND))
    limit = max(1, round(args.seconds * fps)) if args.seconds else None
    settings = {"video": args.video.name, "bytes": args.video.stat().st_size, "model": args.model,
                "tile": DEFAULT_TILE, "every": every, "limit": limit}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    boxes_path = args.output.with_suffix(".boxes.json")

    if args.reuse:
        detections, total = load_boxes(boxes_path, settings)
    else:
        detections, total = detect_video(args.video, load(args.model, args.device), every, limit)
        save_boxes(boxes_path, settings, detections, total)
        print(f"saved {boxes_path}")

    model = DETECTORS[args.model]
    planes = track(detections, fps, total, model.start_score, model.keep_score)
    count = len({p["id"] for frame in planes.values() for p in frame})
    print(f"{count} plane tracks, drawing {total} frames", flush=True)
    write_video(args.video, args.output, planes, fps, total, 1 if args.full_size else 0.5)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
