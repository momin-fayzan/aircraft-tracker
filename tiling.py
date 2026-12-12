"""Run a detector over a whole frame by cutting it into overlapping tiles.

The model sees one tile at a time, so one plane can be boxed in several tiles,
or cut by a tile edge. merge() turns that into one box per plane.
"""

DEFAULT_TILE = 1280
SAME_PLANE = 0.4  # overlap, as a share of the smaller box, for a cut box to be part of another


def starts(length, tile):
    """Tile start positions, overlapping by a fifth, that cover the whole length."""
    last = max(0, length - tile)
    return sorted({*range(0, last, tile - tile // 5), last})


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def merge(found):
    """Remove duplicates where tiles overlap, joining planes cut by a tile edge.

    found holds (box, score, cut), where cut means it touches an inner tile edge.
    Only boxes of similar confidence are joined, so a huge weak box cannot
    swallow a good one.
    """
    found, kept = sorted(found, key=lambda f: -f[1]), []
    for box, score, cut in found:
        for k in kept:
            inter = overlap(box, k["box"])
            share = inter / min(area(box), area(k["box"]))
            similar = score >= 0.5 * k["score"]
            if cut and k["cut"] and similar and share > SAME_PLANE:  # two parts of one plane: join them
                b = k["box"]
                k["box"] = [min(b[0], box[0]), min(b[1], box[1]), max(b[2], box[2]), max(b[3], box[3])]
                break
            if k["cut"] and not cut and similar and share > SAME_PLANE:  # the whole plane replaces the part
                k["box"], k["cut"] = list(box), False
                break
            if cut and share > SAME_PLANE and area(box) <= area(k["box"]):  # a part of a plane already found
                break
            if inter / (area(box) + area(k["box"]) - inter) > 0.5:  # plain duplicate
                break
        else:
            kept.append({"box": list(box), "score": score, "cut": cut})
    return [{"box": [round(v, 1) for v in k["box"]], "score": round(k["score"], 4)} for k in kept]


def detect_frame(image, detect, size=DEFAULT_TILE):
    """Boxes for a whole frame: [{"box", "score"}, ...], in frame pixels."""
    h, w = image.shape[:2]
    found = []
    for y in starts(h, size):
        for x in starts(w, size):
            tile = image[y:y + size, x:x + size]
            th, tw = tile.shape[:2]
            for (x1, y1, x2, y2), score in detect(tile):
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(tw, x2), min(th, y2)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                cut = ((x1 < 3 and x > 0) or (y1 < 3 and y > 0) or
                       (x2 > tw - 3 and x + tw < w) or (y2 > th - 3 and y + th < h))
                found.append(([x1 + x, y1 + y, x2 + x, y2 + y], score, cut))
    return merge(found)
