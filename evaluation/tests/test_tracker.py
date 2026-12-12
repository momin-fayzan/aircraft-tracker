import importlib.util
import unittest
from pathlib import Path

TRACKER_PATH = Path(__file__).resolve().parents[2] / "tracker.py"
spec = importlib.util.spec_from_file_location("tracker", TRACKER_PATH)
tracker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracker)


def box(x, y=0, width=10, height=10):
    return [x, y, x + width, y + height]


def detection(x, score=0.9):
    return {"box": box(x), "score": score}


def point(frame, x, y=0):
    return frame, box(x, y), 0.9


class LinkTests(unittest.TestCase):
    def test_weak_boxes_can_continue_but_cannot_start_tracks(self):
        frames = {i: [detection(0, tracker.KEEP_SCORE), detection(80, tracker.KEEP_SCORE)]
                  for i in range(tracker.MIN_BOXES + 1)}
        frames[1][0] = detection(0, tracker.START_SCORE)
        planes = tracker.link(frames, fps=10)
        self.assertEqual(planes, [[(i, box(0), frames[i][0]["score"])
                                   for i in range(1, len(frames))]])

    def test_gap_limit_is_inclusive_then_starts_a_new_track(self):
        fps = 10
        limit = int(fps * tracker.MAX_GAP)
        count = tracker.MIN_BOXES
        for gap, splits in [(limit, False), (limit + 1, True)]:
            with self.subTest(gap=gap):
                first = list(range(count))
                second = list(range(first[-1] + gap, first[-1] + gap + count))
                frames = {i: [detection(0)] for i in first + second}
                tracks = tracker.link(frames, fps)
                self.assertEqual([[p[0] for p in t] for t in tracks],
                                 [first, second] if splits else [first + second])

    def test_short_tracks_are_dropped(self):
        frames = {i: [detection(0), detection(80)] for i in range(tracker.MIN_BOXES)}
        frames[max(frames)].pop()
        self.assertEqual(tracker.link(frames, 10), [[point(i, 0) for i in frames]])

    def check_crossing(self, east, west, weak_frame=None):
        frames = {}
        for i, (a, b) in enumerate(zip(east, west)):
            score = tracker.KEEP_SCORE if i == weak_frame else 0.9
            pair = [detection(a, score), detection(b, score)]
            frames[i] = pair if i % 2 == 0 else pair[::-1]
        planes = sorted(tracker.link(frames, 10), key=lambda plane: plane[0][1][0])
        expected = [[(i, box(x)) for i, x in enumerate(path)] for path in (east, west)]
        actual = [[(frame, coords) for frame, coords, _ in plane] for plane in planes]
        self.assertEqual(actual, expected)

    def test_crossing_tracks_keep_identity_despite_detection_order(self):
        self.check_crossing([5, 10, 15, 20, 25, 30], [40, 35, 30, 25, 20, 15])

    def test_crossing_with_two_weak_boxes_and_a_unique_feasible_pairing(self):
        # At frame 3 the predicted left edges are 20 and 25. Both observed
        # boxes shift left by four pixels. The westbound track can only take
        # the box at 21, while the eastbound track can take either 16 or 21.
        self.check_crossing([5, 10, 15, 16, 25, 30], [40, 35, 30, 21, 20, 15], weak_frame=3)


class ClosenessTests(unittest.TestCase):
    def test_overlap_fits_and_distant_box_is_rejected(self):
        history = [point(0, 0), point(1, 0)]
        for weak in (False, True):
            with self.subTest(weak=weak):
                self.assertIsNotNone(tracker.closeness(history, box(0), box(2), weak))
                self.assertIsNone(tracker.closeness(history, box(0), box(100), weak))

    def test_nearby_box_without_overlap_requires_strong_detection(self):
        history = [point(0, 0), point(1, 0)]
        self.assertIsNotNone(tracker.closeness(history, box(0), box(10), weak=False))
        self.assertIsNone(tracker.closeness(history, box(0), box(10), weak=True))

    def test_rejects_excessive_growth_and_shrinkage(self):
        for width in (3, 30):
            with self.subTest(width=width):
                self.assertIsNone(tracker.closeness([point(0, 0)], box(0),
                                                    box(0, width=width), weak=False))


class MatchTests(unittest.TestCase):
    def test_competing_tracks_and_boxes_pick_best_fit_only_once(self):
        worse, better = [point(0, 3)], [point(0, 0)]
        far, exact = detection(80), detection(0)
        unseen, unused = tracker.match([worse, better], [far, exact], 1, weak=False)
        self.assertEqual(unseen, [[point(0, 3)]])
        self.assertEqual(unused, [far])
        self.assertEqual(better, [point(0, 0), point(1, 0)])

    def test_one_track_with_two_plausible_boxes_keeps_only_the_best(self):
        plane = [point(0, 0)]
        unused = detection(2)
        self.assertEqual(tracker.match([plane], [unused, detection(1)], 1, False), ([], [unused]))
        self.assertEqual(plane, [point(0, 0), point(1, 1)])


class PredictTests(unittest.TestCase):
    def test_single_box_stays_put(self):
        self.assertEqual(tracker.predict([point(4, 7)], 9), box(7))

    def test_steady_motion_continues_on_both_axes(self):
        self.assertEqual(tracker.predict([point(1, 2, 8), point(2, 5, 6)], 3), box(8, 4))

    def test_missed_observations_use_elapsed_frames_for_velocity_and_extrapolation(self):
        history = [point(0, 2, 20), point(1, 5, 18), point(4, 14, 12)]
        self.assertEqual(tracker.predict(history, 7), box(23, 6))


class OutputTests(unittest.TestCase):
    def test_smooth_preserves_ends_and_reduces_wobble(self):
        points = [point(0, 0), point(1, 6), point(2, 0)]
        self.assertEqual(tracker.smooth(points), [point(0, 0), point(1, 2), point(2, 0)])

    def test_smooth_skips_uneven_gaps(self):
        points = [point(0, 0), point(1, 6), point(4, 0)]
        self.assertEqual(tracker.smooth(points), points)

    def test_fill_emits_each_frame_once_and_interpolates_midpoint(self):
        points = [point(3, 4), (7, [12, 4, 26, 18], 0.5), point(9, 20)]
        filled = list(tracker.fill(points))
        self.assertEqual([p[0] for p in filled], list(range(3, 10)))
        self.assertEqual(filled[2][1], [8, 2, 20, 14])
        self.assertAlmostEqual(filled[2][2], 0.7)
        self.assertEqual([filled[i] for i in (0, 4, 6)], points)

    def test_track_returns_every_frame_for_empty_input(self):
        self.assertEqual(tracker.track({}, 10, 3), {0: [], 1: [], 2: []})
        self.assertEqual(tracker.track({}, 10, 0), {})

    def test_track_fills_frames_and_holds_final_box(self):
        result = tracker.track({1: [detection(0)], 3: [detection(4)], 5: [detection(8)]}, 10, 9)
        self.assertEqual(set(result), set(range(9)))
        self.assertEqual(result[0], [])
        for frame, x in enumerate([0, 2, 4, 6, 8, 8, 8, 8], start=1):
            self.assertEqual(result[frame], [{"id": 1, "box": box(x), "score": 0.9}])


class IouTests(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(tracker.iou(box(0), box(0)), 1)

    def test_separate(self):
        self.assertEqual(tracker.iou(box(0), box(12)), 0)

    def test_partial(self):
        self.assertAlmostEqual(tracker.iou(box(0), box(5)), 1 / 3)


class AssignmentRegressionTests(unittest.TestCase):
    def test_unmatched_tracks_and_boxes_in_rectangular_assignments(self):
        for starts, xs in [([0, 40, 80], [40, 200]), ([0, 40], [80, 40, 200])]:
            with self.subTest(starts=starts, xs=xs):
                planes = [[point(0, x)] for x in starts]
                boxes = [detection(x) for x in xs]
                unseen, unused = tracker.match(planes, boxes, 1, weak=True)
                self.assertEqual(unseen, [[point(0, x)] for x in starts if x != 40])
                self.assertEqual(unused, [detection(x) for x in xs if x != 40])
                self.assertEqual(planes[starts.index(40)], [point(0, 40), point(1, 40)])

    def test_reacquires_moving_plane_with_weak_box_after_two_misses(self):
        frames = {0: [detection(0)], 1: [detection(5)], 2: [detection(10)],
                  3: [], 4: [], 5: [detection(25, tracker.KEEP_SCORE)]}
        self.assertEqual(tracker.link(frames, 10),
                         [[point(0, 0), point(1, 5), point(2, 10), (5, box(25), tracker.KEEP_SCORE)]])

    def test_matched_track_cannot_consume_a_second_box_in_weak_pass(self):
        frames = {i: [detection(0)] for i in range(3)}
        frames[3] = [detection(0, tracker.KEEP_SCORE), detection(2)]
        self.assertEqual(tracker.link(frames, 10), [[point(0, 0), point(1, 0), point(2, 0), point(3, 2)]])
