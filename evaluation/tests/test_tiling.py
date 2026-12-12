import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


TILING_PATH = Path(__file__).resolve().parents[2] / "tiling.py"
spec = importlib.util.spec_from_file_location("tiling", TILING_PATH)
tiling = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tiling)

RED_PLANE = [4828, 1654, 5366, 1787]
RED_PLANE_PIECE = [5120, 1677, 5567, 1792]


class BoxMathTests(unittest.TestCase):
    def test_area_uses_width_times_height(self):
        self.assertEqual(tiling.area([-3, 2, 7, 6]), 40)

    def test_overlap_is_symmetric_for_partly_overlapping_boxes(self):
        first, second = [0, 0, 10, 10], [4, 6, 13, 14]
        self.assertEqual(tiling.overlap(first, second), 24)
        self.assertEqual(tiling.overlap(second, first), 24)

    def test_contained_box_overlaps_by_its_entire_area(self):
        self.assertEqual(tiling.overlap([0, 0, 10, 10], [2, 3, 6, 5]), 8)

    def test_overlap_is_zero_for_touching_or_disjoint_boxes(self):
        for other in ([10, 2, 14, 8], [2, 10, 8, 14], [12, 12, 14, 14]):
            with self.subTest(other=other):
                self.assertEqual(tiling.overlap([0, 0, 10, 10], other), 0)


class TileStartsTests(unittest.TestCase):
    def test_single_start_when_one_tile_covers_the_side(self):
        for length in (12, 20):
            with self.subTest(length=length):
                self.assertEqual(tiling.starts(length, 20), [0])

    def test_starts_use_regular_stride_and_end_flush_with_frame(self):
        self.assertEqual(tiling.starts(62, 20), [0, 16, 32, 42])

    def test_final_start_appears_once_when_it_aligns_with_stride(self):
        self.assertEqual(tiling.starts(52, 20), [0, 16, 32])


class MergeTests(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(tiling.merge([]), [])

    def test_plain_duplicate_is_dropped_and_separate_plane_is_kept(self):
        first = [30, 30, 40, 40]
        second = [0, 0, 10, 10]
        duplicate = [1, 0, 11, 10]

        result = tiling.merge([(duplicate, 0.6, False), (second, 0.8, False), (first, 0.9, False)])

        self.assertEqual(result, [{"box": first, "score": 0.9}, {"box": second, "score": 0.8}])

    def test_red_plane_piece_is_dropped_when_whole_box_scores_higher(self):
        result = tiling.merge([(RED_PLANE_PIECE, 0.65, True), (RED_PLANE, 0.9, False)])
        self.assertEqual(result, [{"box": RED_PLANE, "score": 0.9}])

    def test_whole_box_replaces_higher_scoring_piece_and_clears_cut_flag(self):
        later_piece = ([5200, 1654, 5500, 1787], 0.6, True)
        result = tiling.merge([(RED_PLANE, 0.65, False), (RED_PLANE_PIECE, 0.9, True), later_piece])
        self.assertEqual(result, [{"box": RED_PLANE, "score": 0.9}])

    def test_two_cut_boxes_join_into_the_smallest_enclosing_rectangle(self):
        result = tiling.merge([([0, 2, 10, 12], 0.9, True), ([4, 0, 14, 10], 0.65, True)])
        self.assertEqual(result, [{"box": [0, 0, 14, 12], "score": 0.9}])

    def test_larger_low_confidence_cut_box_does_not_expand_kept_box(self):
        first = [0, 2, 10, 12]
        second = [4, 0, 15, 10]
        result = tiling.merge([(first, 0.9, True), (second, 0.44, True)])
        self.assertEqual(result, [{"box": first, "score": 0.9}, {"box": second, "score": 0.44}])

    def test_exactly_forty_percent_overlap_does_not_drop_cut_box(self):
        whole = [0, 0, 10, 10]
        cut = [6, 0, 16, 10]
        result = tiling.merge([(whole, 0.9, False), (cut, 0.65, True)])
        self.assertEqual(result, [{"box": whole, "score": 0.9}, {"box": cut, "score": 0.65}])

    def test_result_rounds_coordinates_and_score(self):
        result = tiling.merge([([1.24, 2.27, 8.76, 9.93], 0.87654, False)])
        self.assertEqual(result, [{"box": [1.2, 2.3, 8.8, 9.9], "score": 0.8765}])


class DetectFrameTests(unittest.TestCase):
    def test_tiles_are_cropped_and_boxes_are_shifted_and_marked(self):
        frame = np.arange(36 * 36 * 3, dtype=np.uint16).reshape(36, 36, 3)
        detect = Mock(side_effect=[
            [
                ([0, 0, 8, 8], 0.9),
                ([16, 7, 18, 13], 0.8),
                ([7, 16, 13, 18], 0.7),
                ([13, 8, 17, 12], 0.6),
            ],
            [],
            [],
            [
                ([2, 7, 8, 13], 0.55),
                ([7, 2, 13, 8], 0.5),
                ([12, 12, 20, 20], 0.45),
            ],
        ])

        # The public result omits the cut flag, so inspect the input to merge.
        with patch.object(tiling, "merge") as merge:
            tiling.detect_frame(frame, detect, size=20)

        self.assertEqual(detect.call_count, 4)
        for call, (y, x) in zip(detect.call_args_list, [(0, 0), (0, 16), (16, 0), (16, 16)]):
            np.testing.assert_array_equal(call.args[0], frame[y:y + 20, x:x + 20])
        merge.assert_called_once_with([
            ([0, 0, 8, 8], 0.9, False),
            ([16, 7, 18, 13], 0.8, True),
            ([7, 16, 13, 18], 0.7, True),
            ([13, 8, 17, 12], 0.6, False),
            ([18, 23, 24, 29], 0.55, True),
            ([23, 18, 29, 24], 0.5, True),
            ([28, 28, 36, 36], 0.45, False),
        ])

    def test_boxes_are_clipped_and_undersized_boxes_are_discarded(self):
        frame = np.zeros((12, 16, 3), dtype=np.uint8)
        detect = Mock(return_value=[
            ([-4, -2, 20, 15], 0.9),
            ([15, 4, 20, 8], 0.8),
            ([4, 11, 9, 15], 0.7),
            ([5, 5, 7, 7], 0.6),
        ])

        result = tiling.detect_frame(frame, detect, size=20)

        self.assertEqual(detect.call_count, 1)
        self.assertEqual(detect.call_args.args[0].shape, frame.shape)
        self.assertEqual(result, [
            {"box": [0, 0, 16, 12], "score": 0.9},
            {"box": [5, 5, 7, 7], "score": 0.6},
        ])

    def test_detections_from_neighboring_tiles_merge_in_frame_coordinates(self):
        frame = np.zeros((20, 30, 3), dtype=np.uint8)
        detect = Mock(side_effect=[
            [([5, 5, 17, 14], 0.9)],
            [([0, 6, 8, 14], 0.65)],
        ])

        result = tiling.detect_frame(frame, detect, size=20)

        self.assertEqual(result, [{"box": [5, 5, 17, 14], "score": 0.9}])
