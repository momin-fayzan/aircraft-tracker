"""Hand-label aircraft in a video to build an answer key for scoring models.

A desktop app. No model is involved: the only boxes ever pre-filled are your
own, copied from the previous confirmed frame.

Usage:
    python label_tool.py video.mp4    # first run: extracts frames, then opens
    python label_tool.py              # later runs: reopens the same frames

Output: ground_truth/labels.json, boxes as [x1, y1, x2, y2] in full-frame pixels.
"""

import copy
import json
import os
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import cv2

HERE = Path(__file__).resolve().parent
OUT = HERE / "ground_truth"
FRAMES = OUT / "frames"
INDEX = OUT / "frames.json"
LABELS = OUT / "labels.json"
FIXES = OUT / "fixes.json"  # review notes, shown in purple and never saved as labels
EVERY_SECONDS = 3

HELP = ("LEFT drag: draw   LEFT click a box: select, then drag inside to move or its edges to resize   "
        "RIGHT click twice on a box: delete\n"
        "F: full picture   1 / 2 / 3: left / middle / right close-up   I: ignore   P: show / hide purple fixes   Z: undo   "
        "Enter: confirm + next   Left / Right: browse   Esc: deselect")
GRAB = 6          # screen pixels around an edge that count as grabbing it
DRAG = 4          # screen pixels the mouse must move before it is a drag, not a click
DELETE_SECONDS = 1.5  # the second right click must come within this time


def write_json(path, data):
    """Write to a temp file first so a crash cannot corrupt saved labels."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def extract(video):
    FRAMES.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise SystemExit(f"Could not open {video}")

    # Read in order rather than seeking: seeking in HEVC can land on the wrong frame.
    step = max(1, round(fps * EVERY_SECONDS))
    index, n = [], 0
    while cap.grab():
        if n % step == 0:
            ok, image = cap.retrieve()
            if not ok:
                raise SystemExit(f"Could not decode frame {n}")
            name = f"frame_{n:06d}.jpg"
            cv2.imwrite(str(FRAMES / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            index.append({"file": name, "frame": n, "time": round(n / fps, 3),
                          "width": image.shape[1], "height": image.shape[0]})
            print(f"saved {name} ({len(index)})")
        n += 1
    cap.release()
    write_json(INDEX, index)


class Labeler:
    """Left button draws and edits; right button only ever deletes."""

    def __init__(self, root):
        self.root = root
        self.frames = json.loads(INDEX.read_text())
        self.labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
        self.fixes = json.loads(FIXES.read_text()) if FIXES.exists() else {}
        self.show_fixes = True
        self.img = self.photo = self.view = self.drag = None  # view = (scale, x, y)
        self.cur, self.sel, self.hover, self.boxes, self.undo = 0, None, None, [], []
        self.dirty, self.region, self.armed = False, None, None  # armed = (target, time)
        self.pending = self.image_stale = False

        root.title("Aircraft labeler")
        root.geometry("1500x720")
        self.info = tk.Label(root, anchor="w", font=("Helvetica", 14, "bold"))
        self.info.pack(fill="x", padx=8)
        tk.Label(root, text=HELP, anchor="w", justify="left").pack(fill="x", padx=8)
        self.cv = tk.Canvas(root, bg="#111", highlightthickness=0, cursor="crosshair")
        self.cv.pack(fill="both", expand=True)

        c = self.cv
        c.bind("<Configure>", lambda e: self.show(self.region))
        c.bind("<Motion>", self.hovering)
        c.bind("<Leave>", self.left)
        c.bind("<ButtonPress-1>", self.press)
        c.bind("<B1-Motion>", self.motion)
        c.bind("<ButtonRelease-1>", self.release)
        # Right click is button 2 or 3 depending on the system; Ctrl+click is the Mac version.
        for event in ("<ButtonPress-2>", "<ButtonPress-3>", "<Control-ButtonPress-1>"):
            c.bind(event, self.right_click)
        for key, action in {
            "<Return>": lambda: self.go(self.cur + 1, True),
            "<Right>": lambda: self.go(self.cur + 1, False),
            "<Left>": lambda: self.go(self.cur - 1, False),
            "f": lambda: self.show(None), "1": lambda: self.show(0),
            "2": lambda: self.show(1), "3": lambda: self.show(2),
            "p": self.toggle_fixes, "z": self.undo_last, "i": self.toggle_ignore, "<Escape>": self.deselect,
        }.items():
            root.bind(key, lambda e, a=action: None if self.drag else a())
        root.protocol("WM_DELETE_WINDOW", self.close)

        todo = [i for i in range(len(self.frames)) if not self.confirmed(i)]
        self.load(todo[0] if todo else 0)

    # ---- frames and saving ----
    def entry(self, i):
        return self.labels.get(self.frames[i]["file"])

    def confirmed(self, i):
        e = self.entry(i)
        return bool(e and e["confirmed"])

    def load(self, i):
        img = cv2.imread(str(FRAMES / self.frames[i]["file"]))
        if img is None:
            messagebox.showerror("Error", f"Could not load {self.frames[i]['file']}")
            return
        self.img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.cur, self.undo, self.dirty = i, [], False
        self.sel = self.hover = self.armed = None
        source = self.entry(i)
        if source is None:  # new frame: carry over the last confirmed boxes
            source = next((self.entry(j) for j in range(i - 1, -1, -1) if self.confirmed(j)), None)
        self.boxes = copy.deepcopy(source["boxes"]) if source else []
        self.redraw(image=True)

    def save(self, confirmed):
        name = self.frames[self.cur]["file"]
        new = {**self.labels, name: {"boxes": copy.deepcopy(self.boxes), "confirmed": confirmed}}
        try:
            write_json(LABELS, new)
        except OSError as e:
            messagebox.showerror("Save failed", f"Staying on this frame.\n{e}")
            return False
        self.labels, self.dirty = new, False
        return True

    def go(self, to, confirm):
        if confirm or self.dirty:
            if not self.save(confirm or self.confirmed(self.cur)):
                return
        if 0 <= to < len(self.frames):
            self.load(to)
        else:
            self.redraw()

    def close(self):
        if not self.dirty or self.save(self.confirmed(self.cur)):
            self.root.destroy()

    # ---- view: the picture changes only with F, 1, 2 and 3 ----
    def show(self, region):
        """Fit the whole frame (None) or one close-up of the ground (0, 1 or 2)."""
        if self.img is None:
            return
        self.region = region
        h, w = self.img.shape[:2]
        x1, y1, x2, y2 = 0, 0, w, h
        if region is not None:  # overlapping thirds, without the empty upper sky
            width = 0.36 * w
            x1 = region * (w - width) / 2
            x2, y1 = x1 + width, 0.45 * h
        cw, ch = self.cv.winfo_width(), self.cv.winfo_height()
        s = min(cw / (x2 - x1), ch / (y2 - y1))
        self.view = (s, cw / 2 - (x1 + x2) / 2 * s, ch / 2 - (y1 + y2) / 2 * s)
        self.redraw(image=True)

    def to_image(self, e):
        s, x, y = self.view
        return (e.x - x) / s, (e.y - y) / s

    def redraw(self, image=False):
        """Queue one redraw. The picture itself is redrawn only when it changed."""
        self.image_stale |= image
        if not self.pending:
            self.pending = True
            self.root.after_idle(self.draw)

    def draw(self):
        self.pending = False
        if self.img is None or self.view is None:
            return
        if self.image_stale:
            self.image_stale = False
            self.cv.delete("all")
            self.draw_image()
        self.cv.delete("box")
        s, x, y = self.view
        armed_at = self.armed[0] if self.armed else None
        fixes = self.frame_fixes()
        for i, f in enumerate(fixes):
            if f["box"]:
                x1, y1, x2, y2 = f["box"]
                p = (x1 * s + x, y1 * s + y, x2 * s + x, y2 * s + y)
                armed = armed_at == ("fix", i)
                self.cv.create_rectangle(*p, outline="#ff8800" if armed else "#c040ff",
                                         width=4 if armed else 3, tags="box")
                self.cv.create_text(p[0], p[3] + 4, anchor="nw", fill="#ff8800" if armed else "#e0a0ff",
                                    tags="box", text="right click again to delete" if armed else f["note"])
        for i, o in enumerate(self.boxes):
            x1, y1, x2, y2 = o["box"]
            p = (x1 * s + x, y1 * s + y, x2 * s + x, y2 * s + y)
            armed = armed_at == ("box", i)
            color = ("#ff8800" if armed else "#ffff00" if i == self.sel else
                     "#66ccff" if i == self.hover else "#aaaaaa" if o["ignore"] else "#ff3333")
            self.cv.create_rectangle(*p, outline=color, width=4 if armed else 2,
                                     dash=(5, 4) if o["ignore"] else (), tags="box")
            if armed:
                self.cv.create_text(p[0], p[1] - 4, anchor="sw", fill=color, tags="box",
                                    text="right click again to delete")
        done = sum(self.confirmed(i) for i in range(len(self.frames)))
        state = "UNSAVED" if self.dirty else "confirmed" if self.confirmed(self.cur) else "not confirmed"
        self.info.config(text=f"Frame {self.cur + 1}/{len(self.frames)}   "
                              f"t={self.frames[self.cur]['time']:.0f}s   boxes: {len(self.boxes)}   "
                              f"confirmed: {done}   [{state}]"
                              + ("   FIX: " + "; ".join(f["note"] for f in fixes) if fixes else ""))

    def draw_image(self):
        s, x, y = self.view
        h, w = self.img.shape[:2]
        cw, ch = self.cv.winfo_width(), self.cv.winfo_height()
        x1, y1 = max(0, int(-x / s)), max(0, int(-y / s))
        x2, y2 = min(w, int((cw - x) / s) + 2), min(h, int((ch - y) / s) + 2)
        if x2 <= x1 or y2 <= y1:
            return
        size = (max(1, round((x2 - x1) * s)), max(1, round((y2 - y1) * s)))
        part = cv2.resize(self.img[y1:y2, x1:x2], size,
                          interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        self.photo = tk.PhotoImage(data=b"P6 %d %d 255\n" % size + part.tobytes(), format="PPM")
        self.cv.create_image(x1 * s + x, y1 * s + y, image=self.photo, anchor="nw")

    # ---- what is under the mouse ----
    def hit(self, p):
        """Smallest box under the mouse, if any."""
        found = [((b[2] - b[0]) * (b[3] - b[1]), i) for i, b in enumerate(o["box"] for o in self.boxes)
                 if b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]]
        return min(found)[1] if found else None

    def grab(self, p):
        """Coordinates of the selected box a drag would change: all four inside
        it, one or two at an edge or corner, none away from it."""
        if self.sel is None:
            return []
        x1, y1, x2, y2 = self.boxes[self.sel]["box"]
        out = GRAB / self.view[0]
        if not (x1 - out <= p[0] <= x2 + out and y1 - out <= p[1] <= y2 + out):
            return []
        dx, dy = min(out, (x2 - x1) / 4), min(out, (y2 - y1) / 4)  # leave room to move small boxes
        coords = [0] if p[0] <= x1 + dx else [2] if p[0] >= x2 - dx else []
        coords += [1] if p[1] <= y1 + dy else [3] if p[1] >= y2 - dy else []
        return coords or [0, 1, 2, 3]

    def hovering(self, e):
        if self.view is None or self.drag:
            return
        p = self.to_image(e)
        coords, hover = self.grab(p), self.hit(p)
        both = any(c % 2 for c in coords) and any(c % 2 == 0 for c in coords)
        cursor = ("crosshair" if not coords else "fleur" if len(coords) == 4 else "sizing" if both else
                  "sb_v_double_arrow" if coords[0] % 2 else "sb_h_double_arrow")
        if self.cv["cursor"] != cursor:
            self.cv.config(cursor=cursor)
        if hover != self.hover:
            self.hover = hover
            self.redraw()

    def left(self, e):
        self.hover = None
        self.redraw()

    # ---- left button: draw, select, move, resize ----
    def press(self, e):
        if self.view is None or self.drag:
            return
        self.armed = None
        p = self.to_image(e)
        coords = self.grab(p)
        self.drag = {"at": (e.x, e.y), "p": p, "coords": coords, "moved": False,
                     "before": copy.deepcopy(self.boxes),
                     "start": list(self.boxes[self.sel]["box"]) if coords else None}

    def motion(self, e):
        d = self.drag
        if not d:
            return
        if not d["moved"]:
            if max(abs(e.x - d["at"][0]), abs(e.y - d["at"][1])) < DRAG:
                return  # still just a click
            d["moved"] = True
            if not d["coords"]:
                self.boxes.append({"box": [*d["p"], *d["p"]], "ignore": False})
                self.sel = len(self.boxes) - 1
        p = self.to_image(e)
        if d["coords"]:
            box = list(d["start"])
            for c in d["coords"]:
                box[c] += p[c % 2] - d["p"][c % 2]
        else:
            box = [*d["p"], *p]
        self.boxes[self.sel]["box"] = box
        self.redraw()

    def release(self, e):
        if not self.drag:
            return
        self.motion(e)
        d, self.drag = self.drag, None
        if not d["moved"]:
            self.sel = self.hit(d["p"])  # a click selects, or deselects on empty ground
            self.redraw()
            return
        h, w = self.img.shape[:2]
        x1, y1, x2, y2 = self.boxes[self.sel]["box"]
        xs = sorted(round(max(0, min(w, v))) for v in (x1, x2))
        ys = sorted(round(max(0, min(h, v))) for v in (y1, y2))
        if xs[1] - xs[0] < 4 or ys[1] - ys[0] < 4:  # too thin to be a plane
            self.boxes = d["before"]
            if not d["coords"]:
                self.sel = None
        else:
            self.boxes[self.sel]["box"] = [xs[0], ys[0], xs[1], ys[1]]
            if self.boxes != d["before"]:
                self.undo.append(d["before"])
                self.dirty = True
        self.redraw()

    # ---- right button: delete ----
    def frame_fixes(self):
        """Purple fixes on this frame, or none while they are hidden."""
        return self.fixes.get(self.frames[self.cur]["file"], []) if self.show_fixes else []

    def delete_target(self, p):
        """What a right click at p refers to. Purple comes before your own boxes,
        so clearing a purple box you traced never deletes your label."""
        found = [((b[2] - b[0]) * (b[3] - b[1]), i) for i, f in enumerate(self.frame_fixes())
                 if (b := f["box"]) and b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]]
        if found:
            return "fix", min(found)[1]
        i = self.hit(p)
        return None if i is None else ("box", i)

    def right_click(self, e):
        """Delete what is under the cursor on the second right click."""
        if self.view is None or self.drag:
            return
        target, now = self.delete_target(self.to_image(e)), time.monotonic()
        if target and self.armed and self.armed[0] == target and now - self.armed[1] < DELETE_SECONDS:
            self.armed = None
            if target[0] == "fix":
                self.delete_fix(target[1])
            else:
                self.change()
                del self.boxes[target[1]]
                self.sel = self.hover = None
        else:
            self.armed = None if target is None else (target, now)
            if self.armed:
                self.root.after(int(DELETE_SECONDS * 1000), self.disarm, self.armed)
        self.redraw()

    def delete_fix(self, i):
        old = self.frame_fixes()
        if self.save_fixes(old[:i] + old[i + 1:]):
            self.undo.append(("fixes", old))

    def save_fixes(self, fixes):
        new = {**self.fixes, self.frames[self.cur]["file"]: fixes}
        try:
            write_json(FIXES, new)
        except OSError as e:
            messagebox.showerror("Save failed", str(e))
            return False
        self.fixes = new
        return True

    def disarm(self, armed):
        if self.armed is armed:
            self.armed = None
            self.redraw()

    # ---- edits ----
    def change(self):
        self.undo.append(copy.deepcopy(self.boxes))
        self.dirty = True
        self.redraw()

    def toggle_ignore(self):
        if self.sel is not None:
            self.change()
            self.boxes[self.sel]["ignore"] = not self.boxes[self.sel]["ignore"]

    def undo_last(self):
        if self.undo:
            last = self.undo.pop()
            if isinstance(last, tuple):  # a deleted purple fix
                self.save_fixes(last[1])
            else:
                self.boxes, self.dirty = last, True
            self.sel = self.hover = self.armed = None
            self.redraw()

    def toggle_fixes(self):
        self.show_fixes = not self.show_fixes
        self.armed = None
        self.redraw()

    def deselect(self):
        self.sel = self.armed = None
        self.redraw()


if __name__ == "__main__":
    if not INDEX.exists() or not any(FRAMES.glob("*.jpg")):
        if len(sys.argv) != 2:
            raise SystemExit(__doc__)
        extract(sys.argv[1])
    root = tk.Tk()
    Labeler(root)
    root.mainloop()
