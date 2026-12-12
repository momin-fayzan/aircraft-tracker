import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

APP_DIR = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(APP_DIR), *sys.path]):
    import main


class ReadFramesTests(unittest.TestCase):
    def test_only_sampled_frames_are_decoded(self):
        cap = Mock()
        position = -1
        decoded = []

        def grab():
            nonlocal position
            position += 1
            return position < 7

        def retrieve():
            decoded.append(position)
            return True, f"image {position}"

        cap.grab.side_effect = grab
        cap.retrieve.side_effect = retrieve
        with patch.object(main, "open_video", return_value=(cap, 20)):
            frames = list(main.read_frames("clip.mp4", every=3))

        self.assertEqual(decoded, [0, 3, 6])
        self.assertEqual(frames, [(0, "image 0"), (1, None), (2, None),
                                  (3, "image 3"), (4, None), (5, None), (6, "image 6")])
        cap.release.assert_called_once()

    def test_limit_counts_all_frames_and_stops_before_next_grab(self):
        for limit in (0, 4):
            with self.subTest(limit=limit):
                cap = Mock()
                cap.grab.side_effect = [True] * limit
                cap.retrieve.return_value = (True, "image")
                with patch.object(main, "open_video", return_value=(cap, 20)):
                    frames = list(main.read_frames("clip.mp4", limit=limit, every=3))
                self.assertEqual([n for n, _ in frames], list(range(limit)))
                self.assertEqual(cap.grab.call_count, limit)
                cap.release.assert_called_once()


class LoadBoxesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "clip.boxes.json"
        self.settings = {"video": "clip.mp4", "bytes": 400, "model": "dfine",
                         "tile": 1280, "every": 5, "limit": None}
        self.boxes = [{"box": [10, 20, 30, 40], "score": 0.8}]
        self.path.write_text(json.dumps({"settings": self.settings, "total_frames": 14,
                                        "detections": {"0": [], "10": self.boxes}}))

    def test_restores_integer_frame_numbers_and_preserves_boxes_and_total(self):
        self.assertEqual(main.load_boxes(self.path, self.settings), ({0: [], 10: self.boxes}, 14))

    def test_each_setting_mismatch_refuses_reuse(self):
        changes = {"video": "other.mp4", "bytes": 401, "model": "yolo",
                   "tile": 640, "every": 2, "limit": 10}
        for key, value in changes.items():
            with self.subTest(setting=key), self.assertRaisesRegex(SystemExit, "different settings"):
                main.load_boxes(self.path, {**self.settings, key: value})


class DrawTests(unittest.TestCase):
    def test_half_scale_draws_red_box_and_id_on_resized_frame(self):
        image = np.zeros((120, 140, 3), dtype=np.uint8)
        plane = {"id": 37, "box": [40, 60, 100, 120]}
        with patch.object(main.cv2, "putText", wraps=main.cv2.putText) as label:
            main.draw(image, [plane], scale=0.5)

        for x, y in [(20, 45), (50, 45), (35, 30), (35, 60)]:
            np.testing.assert_array_equal(image[y, x], [0, 0, 255])
        np.testing.assert_array_equal(image[90, 100], [0, 0, 0])
        label.assert_called_once()
        _, text, (x, y), *_ = label.call_args.args
        self.assertEqual((text, x), ("37", 20))
        self.assertTrue(0 < y < 30)
