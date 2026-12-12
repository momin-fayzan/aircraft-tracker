"""Compare model detections with the labels in ground_truth/labels_final.json.

Usage:
    python score.py predictions/yolo.json predictions/dfine.json
    python score.py --check        # test the scorer on cases with known answers

A prediction file lists the boxes found in each frame, in full-frame pixels:
    {"frame_000000.jpg": [{"box": [x1, y1, x2, y2], "score": 0.87}, ...], ...}
"""

import json
import sys
from pathlib import Path

LABELS = Path(__file__).resolve().parent / "ground_truth" / "labels_final.json"
IOUS = (0.5, 0.3)
IGNORE_INSIDE = 0.5      # share of a detection that must lie in an ignore box to be dropped
SMALL_AREA = 96 * 96     # smaller labels than this count as small
STATIONARY_IOU = 0.6     # overlap with a label in a neighbouring frame to count as stationary


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def iou(a, b):
    inter = overlap(a, b)
    return inter / (area(a) + area(b) - inter)


def load_labels():
    """Per frame: (boxes to find, boxes to ignore), in time order."""
    data = json.loads(LABELS.read_text())
    labels = {}
    for name in sorted(data):
        entry = data[name]
        if entry["confirmed"]:
            labels[name] = ([o["box"] for o in entry["boxes"] if not o["ignore"]],
                            [o["box"] for o in entry["boxes"] if o["ignore"]])
    return labels


def load_predictions(path, labels):
    preds = json.loads(Path(path).read_text())
    unknown = sorted(set(preds) - set(labels))
    if unknown:
        raise SystemExit(f"{path}: frames with no labels, e.g. {unknown[0]}")
    for name, found in preds.items():
        for p in found:
            x1, y1, x2, y2 = p["box"]
            if x2 <= x1 or y2 <= y1:
                raise SystemExit(f"{path}: empty box {p['box']} in {name}")
    missing = len(labels) - len(preds)
    if missing:
        print(f"warning: {path} has no entry for {missing} frames; they count as no detections")
    return preds


def match(labels, preds, min_iou):
    """Match detections to labels, highest confidence first.

    Returns a (score, correct) pair per detection that counts, and the score of
    the detection that found each label, keyed by (frame, label index).
    """
    results, found_by = [], {}
    for name, (wanted, ignored) in labels.items():
        for p in sorted(preds.get(name, []), key=lambda p: -p["score"]):
            free = [(iou(p["box"], w), i) for i, w in enumerate(wanted) if (name, i) not in found_by]
            best, i = max(free, default=(0, None))
            if i is not None and best >= min_iou:
                found_by[name, i] = p["score"]
                results.append((p["score"], True))
            elif not any(overlap(p["box"], g) >= IGNORE_INSIDE * area(p["box"]) for g in ignored):
                results.append((p["score"], False))
    return results, found_by


def curve(results, total):
    """(threshold, precision, recall) at every distinct confidence, high to low."""
    results = sorted(results, reverse=True)
    points, correct = [], 0
    for n, (score, ok) in enumerate(results, 1):
        correct += ok
        if n == len(results) or results[n][0] != score:  # keep equal confidences together
            points.append((score, correct / n, correct / total))
    return points


def average_precision(points):
    """Area under the precision-recall curve."""
    ap, last_recall = 0, 0
    for i, (_, _, recall) in enumerate(points):
        ap += (recall - last_recall) * max(p for _, p, _ in points[i:])
        last_recall = recall
    return ap


def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0


def groups(labels):
    """Which labels are small, large, stationary or moving."""
    out = {"small": [], "large": [], "stationary": [], "moving": []}
    names = list(labels)
    for n, name in enumerate(names):
        near = [b for m in (n - 1, n + 1) if 0 <= m < len(names) for b in labels[names[m]][0]]
        for i, box in enumerate(labels[name][0]):
            out["small" if area(box) < SMALL_AREA else "large"].append((name, i))
            still = any(iou(box, b) >= STATIONARY_IOU for b in near)
            out["stationary" if still else "moving"].append((name, i))
    return out


def score(labels, preds, min_iou):
    total = sum(len(wanted) for wanted, _ in labels.values())
    results, found_by = match(labels, preds, min_iou)
    points = curve(results, total)
    # Best F1, at the threshold that gives it.
    threshold, precision, recall = max(points, key=lambda p: f1(p[1], p[2]), default=(None, 0, 0))
    row = {"AP": average_precision(points), "F1": f1(precision, recall), "precision": precision,
           "recall": recall, "threshold": threshold}
    for group, keys in groups(labels).items():
        hits = sum(found_by.get(k, float("-inf")) >= threshold for k in keys) if threshold is not None else 0
        row[group] = hits / len(keys) if keys else None
    return row


def report(files):
    labels = load_labels()
    sets = [(Path(f).stem, load_predictions(f, labels)) for f in files]
    sizes = {g: len(k) for g, k in groups(labels).items()}
    print(f"{len(labels)} frames, {sum(len(w) for w, _ in labels.values())} labels: "
          + ", ".join(f"{n} {g}" for g, n in sizes.items()))
    columns = ["AP", "F1", "precision", "recall", "threshold", "small", "large", "stationary", "moving"]
    for min_iou in IOUS:
        print(f"\nIoU {min_iou}  (last four columns: recall on those labels, at the best-F1 threshold)")
        print(f"{'model':<16}" + "".join(f"{c:>11}" for c in columns))
        for name, preds in sets:
            row = score(labels, preds, min_iou)
            print(f"{name:<16}" + "".join(
                f"{'-':>11}" if row[c] is None else f"{row[c]:>11.3f}" for c in columns))


def check():
    labels = load_labels()
    total = sum(len(wanted) for wanted, _ in labels.values())
    perfect = {n: [{"box": b, "score": 0.9} for b in wanted] for n, (wanted, _) in labels.items()}
    for min_iou in IOUS:
        row = score(labels, perfect, min_iou)
        assert row["AP"] == row["precision"] == row["recall"] == 1, row
        row = score(labels, {}, min_iou)
        assert row["AP"] == row["recall"] == 0, row

        first = next(iter(labels))
        wrong = {**perfect, first: perfect[first] + [{"box": [10, 10, 60, 60], "score": 0.9}]}
        assert abs(score(labels, wrong, min_iou)["precision"] - total / (total + 1)) < 1e-9
        twice = {**perfect, first: perfect[first] + perfect[first][:1]}  # a duplicate is a false alarm
        assert abs(score(labels, twice, min_iou)["precision"] - total / (total + 1)) < 1e-9
        hidden = {n: p + [{"box": b, "score": 0.9} for b in labels[n][1]] for n, p in perfect.items()}
        assert score(labels, hidden, min_iou)["precision"] == 1  # ignore boxes cost nothing
        lost = {**perfect, first: perfect[first][1:]}
        assert abs(score(labels, lost, min_iou)["recall"] - (total - 1) / total) < 1e-9
    print("all checks passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:]:
        report(sys.argv[1:])
    else:
        raise SystemExit(__doc__)
