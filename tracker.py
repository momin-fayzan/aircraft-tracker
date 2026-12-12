"""Link one model's boxes over time into steady planes.

Goes in:   boxes for the frames where the detector ran.
Comes out: boxes with plane IDs for every video frame.

It looks at the whole video, so a plane appears from its first box even though
it is only accepted after several. No model code here.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

START_SCORE = 0.56   # a box this sure can start a plane
KEEP_SCORE = 0.30    # a box this sure can only continue one
MIN_BOXES = 3        # planes with fewer boxes than this are dropped
MAX_GAP = 2.0        # seconds a plane may go unseen
MIN_IOU = 0.2        # overlap with the predicted place that counts as a match
REACH = 1.0          # or: distance from it, in box lengths
REACH_NEW = 1.5      # the same for a plane seen once, whose speed is unknown
MAX_SIZE_CHANGE = 2.5  # a plane cannot change area by more than this between boxes
MATCH_BONUS = 3.0    # value of any match, added to its fit (fits run from -1.5 to 1)


# ---- box math ----
def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def length(b):
    return max(b[2] - b[0], b[3] - b[1])


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = w * h if w > 0 and h > 0 else 0
    return inter / (area(a) + area(b) - inter)


# ---- following planes ----
def predict(points, frame):
    """Where a plane should be at this frame, at its recent speed.

    points is the plane's history: (frame, box, score), oldest first.
    """
    last_frame, box, _ = points[-1]
    if len(points) == 1:
        return box
    old_frame, old_box, _ = points[-3:][0]  # up to three boxes back, so one bad box matters less
    (x0, y0), (x1, y1) = center(old_box), center(box)
    steps = (frame - last_frame) / (last_frame - old_frame)
    dx, dy = (x1 - x0) * steps, (y1 - y0) * steps
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


def closeness(points, expected, box, weak):
    """How well a box fits a plane (higher is better), or None if it cannot be it."""
    ratio = area(box) / area(points[-1][1])
    if not 1 / MAX_SIZE_CHANGE <= ratio <= MAX_SIZE_CHANGE:
        return None
    overlap = iou(expected, box)
    (x0, y0), (x1, y1) = center(expected), center(box)
    distance = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / length(box)
    reach = REACH_NEW if len(points) == 1 else REACH
    if overlap >= MIN_IOU or (not weak and distance <= reach):
        return overlap - distance
    return None


def match(planes, boxes, frame, weak):
    """Give each plane at most one box, choosing the best combination overall.

    Taking the best single pair first could leave a plane with nothing when a
    different pairing fits both. Returns (unmatched planes, unmatched boxes).
    """
    value = np.zeros((len(planes), len(boxes)))  # 0 means the box cannot be that plane
    for i, points in enumerate(planes):
        expected = predict(points, frame)
        for j, b in enumerate(boxes):
            fit = closeness(points, expected, b["box"], weak)
            if fit is not None:
                value[i, j] = MATCH_BONUS + fit
    used_planes, used_boxes = set(), set()
    for i, j in zip(*linear_sum_assignment(value, maximize=True)):
        if value[i, j] > 0:
            used_planes.add(i)
            used_boxes.add(j)
            planes[i].append((frame, boxes[j]["box"], boxes[j]["score"]))
    return ([p for i, p in enumerate(planes) if i not in used_planes],
            [b for j, b in enumerate(boxes) if j not in used_boxes])


def link(detections, fps, start_score=START_SCORE, keep_score=KEEP_SCORE):
    """Turn {frame: [{"box", "score"}, ...]} into planes, each a list of (frame, box, score)."""
    active, finished = [], []
    for frame in sorted(detections):
        lost = [p for p in active if frame - p[-1][0] > MAX_GAP * fps]
        finished += lost
        active = [p for p in active if frame - p[-1][0] <= MAX_GAP * fps]

        boxes = detections[frame]
        strong = [b for b in boxes if b["score"] >= start_score]
        weak = [b for b in boxes if keep_score <= b["score"] < start_score]
        unseen, new = match(active, strong, frame, weak=False)
        match(unseen, weak, frame, weak=True)  # leftover weak boxes are ignored
        active += [[(frame, b["box"], b["score"])] for b in new]
    return [p for p in finished + active if len(p) >= MIN_BOXES]


# ---- filling in and smoothing ----
def smooth(points):
    """Average each box with its neighbors.

    Only where both neighbors are equally far away in time, or the average would
    pull a moving plane off its path. The ends stay as they are.
    """
    out = list(points)
    for i in range(1, len(points) - 1):
        if points[i][0] - points[i - 1][0] != points[i + 1][0] - points[i][0]:
            continue
        boxes = [points[k][1] for k in (i - 1, i, i + 1)]
        out[i] = (points[i][0], [sum(v) / 3 for v in zip(*boxes)], points[i][2])
    return out


def fill(points):
    """One (frame, box, score) for every frame, in straight lines between known boxes."""
    for (f0, b0, s0), (f1, b1, s1) in zip(points, points[1:]):
        for frame in range(f0, f1):
            t = (frame - f0) / (f1 - f0)
            yield frame, [u + (v - u) * t for u, v in zip(b0, b1)], s0 + (s1 - s0) * t
    yield points[-1]


def track(detections, fps, total_frames, start_score=START_SCORE, keep_score=KEEP_SCORE):
    """Boxes for every video frame: {frame: [{"id", "box", "score"}, ...]}."""
    out = {frame: [] for frame in range(total_frames)}
    if not detections:
        return out
    last_detected = max(detections)
    planes = link(detections, fps, start_score, keep_score)
    for number, points in enumerate(sorted(planes, key=lambda p: p[0][0]), 1):
        points = smooth(points)
        if points[-1][0] == last_detected and last_detected < total_frames - 1:
            points.append((total_frames - 1, *points[-1][1:]))  # hold still to the end of the video
        for frame, box, score in fill(points):
            out[frame].append({"id": number, "box": box, "score": score})
    return out
