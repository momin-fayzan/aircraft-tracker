"""The airplane detectors, and the settings that belong to each.

Every loader returns a function that takes an image tile (BGR, as OpenCV reads
it) and returns [(box, score), ...] for the airplanes in it, with boxes as
[x1, y1, x2, y2] in tile pixels. Nothing outside this file needs to know which
model is running.

To add a model: write a loader, then add it to DETECTORS.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # run unsupported steps on the CPU

import cv2

MODELS = Path(__file__).resolve().parent / "models"
MIN_SCORE = 0.05  # weaker boxes are never returned


def best_device():
    """The fastest device available: an NVIDIA GPU, an Apple GPU, or the CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_yolo(device, input_size):
    from ultralytics import YOLO

    MODELS.mkdir(exist_ok=True)
    model = YOLO(str(MODELS / "yolo11l.pt"))
    plane = next(i for i, n in model.names.items() if n == "airplane")

    def detect(tile):
        r = model.predict(tile, imgsz=input_size, conf=MIN_SCORE, classes=[plane],
                          device=device, verbose=False)[0].boxes
        return list(zip(r.xyxy.tolist(), r.conf.tolist()))
    return detect


def load_dfine(device, input_size):
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    name = "ustc-community/dfine-large-coco"
    processor = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForObjectDetection.from_pretrained(name).to(device).eval()
    plane = next(int(i) for i, n in model.config.id2label.items() if n in ("airplane", "aeroplane"))
    size = {"height": input_size, "width": input_size}

    def detect(tile):
        rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
        inputs = processor(images=rgb, size=size, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        r = processor.post_process_object_detection(
            out, target_sizes=[tile.shape[:2]], threshold=MIN_SCORE)[0]
        keep = r["labels"] == plane
        return list(zip(r["boxes"][keep].tolist(), r["scores"][keep].tolist()))
    return detect


def load_gdino(device, input_size):
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    name = "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(name)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(device).eval()
    size = {"shortest_edge": input_size, "longest_edge": 1333}

    def detect(tile):
        image = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
        inputs = processor(images=image, text="a small airplane.", size=size,
                           return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inputs)
        r = processor.post_process_grounded_object_detection(
            out, inputs["input_ids"], threshold=MIN_SCORE, text_threshold=MIN_SCORE,
            target_sizes=[tile.shape[:2]])[0]
        return list(zip(r["boxes"].tolist(), r["scores"].tolist()))
    return detect


@dataclass(frozen=True)
class Detector:
    load: Callable       # (device, input_size) -> detect function
    input_size: int      # what each tile is scaled to for the model
    start_score: float   # a box this sure can start a plane
    keep_score: float    # a box this sure can only continue one


# Confidence means something different for each model, so each has its own scores.
# start_score is the best-F1 threshold on our 60 labeled frames. keep_score is a guess.
DETECTORS = {
    "dfine": Detector(load_dfine, 640, 0.56, 0.30),
    "yolo": Detector(load_yolo, 1280, 0.30, 0.15),
    "gdino": Detector(load_gdino, 800, 0.33, 0.25),
}


def load(name, device=None):
    """Load a detector by name and return its detect function."""
    chosen = DETECTORS[name]
    return chosen.load(device or best_device(), chosen.input_size)
