import csv
import tempfile
from io import StringIO
from pathlib import Path
from unittest import TestCase

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Results

from config.config import CLASS_NAMES
from src.continuity import PathEnds, Sample, candidate_groups
from src.inventory import inventory_csv
from src.observations import read_saved_candidates
from src.survey_filters import SurveySettings, accept_rail, accept_pole, filter_base
from src.video_processor import _Evidence, _Track, _finalize_candidates


class SurveyFilterTest(TestCase):
    def setUp(self):
        self.frame = np.zeros((360, 640, 3), np.uint8)
        self.settings = SurveySettings(check_reflections=True, check_poles=True)

    def test_mask_is_configurable_and_rail_only(self):
        box = [20, 320, 180, 350]
        self.assertFalse(accept_rail(self.frame, box, SurveySettings(check_reflections=False)))
        self.assertTrue(accept_rail(self.frame, box, SurveySettings(dashboard_fraction=0, check_reflections=False)))
        raw = Results(self.frame, "clip", CLASS_NAMES, boxes=torch.tensor([
            [*box, .96, 1], [*box, .81, 3]]))
        self.assertEqual(filter_base(raw, .3, self.settings, False).boxes.cls.tolist(), [3])

    def test_low_shadow_and_rail_with_posts(self):
        box = [20, 260, 240, 310]
        cv2.line(self.frame, (20, 270), (239, 270), (220,)*3, 3)
        self.assertFalse(accept_rail(self.frame, box, self.settings))
        for x in (80, 140, 200):
            cv2.line(self.frame, (x, 270), (x, 308), (220,)*3, 3)
        self.assertTrue(accept_rail(self.frame, box, self.settings))
        self.assertFalse(accept_rail(self.frame, [2, 260, 638, 310], self.settings))

    def test_lamp_and_pole_support(self):
        cv2.line(self.frame, (100, 60), (178, 60), (255,)*3, 3)
        self.assertFalse(accept_pole(self.frame, [90, 50, 190, 75]))
        self.assertFalse(accept_pole(self.frame, [90, 50, 190, 140]))
        cv2.line(self.frame, (139, 60), (139, 139), (255,)*3, 3)
        self.assertTrue(accept_pole(self.frame, [90, 50, 190, 140]))
        self.assertTrue(accept_pole(self.frame, [130, 25, 150, 155]))

    def test_scores_and_reid_features_stay_aligned(self):
        raw = Results(self.frame, "clip", CLASS_NAMES, boxes=torch.tensor([
            [0, 200, 260, 240, .27, 1], [100, 20, 140, 130, .24, 2],
            [120, 230, 330, 260, .24, 0]]))
        raw.feats = torch.arange(3)[:, None]
        settings = SurveySettings(pole_confidence=.20, rail_confidence=.25)
        filtered = filter_base(raw, .3, settings, True)
        self.assertEqual(filtered.boxes.cls.tolist(), [2])
        self.assertEqual(filtered.feats.tolist(), [[1]])
        self.assertEqual(filter_base(raw, .3, settings, False).boxes.cls.tolist(), [1, 2])
        self.assertEqual(len(filter_base(raw, .3, self.settings, True).boxes), 0)

    def test_high_bracket_and_warm_glare_need_a_shaft(self):
        self.assertFalse(accept_pole(self.frame, [120, 10, 160, 100]))
        box = [100, 50, 135, 210]
        self.frame[50:80, 100:135] = (145, 210, 255)
        self.assertFalse(accept_pole(self.frame, box))
        cv2.line(self.frame, (120, 80), (120, 209), (245,)*3, 3)
        self.assertTrue(accept_pole(self.frame, box))

    def test_nested_guardrail_is_one_observation(self):
        from collections import deque
        from src.detector import GuardrailVideoTracker

        tracker = GuardrailVideoTracker.__new__(GuardrailVideoTracker)
        tracker.history = deque(maxlen=2)
        rail = torch.tensor([[350, 205, 639, 265, .68, 1]])
        section = torch.tensor([[360, 210, 520, 235, .54, 1]])
        both = torch.cat([rail, section])
        self.assertTrue(torch.equal(tracker._confirm(both, []), rail))
        self.assertTrue(torch.equal(tracker._confirm(rail, list(section)), rail))

    def test_default_keeps_ambiguous_detections_before_tracking(self):
        raw = Results(self.frame, "clip", CLASS_NAMES, boxes=torch.tensor([
            [110, 60, 160, 90, .42, 2], [0, 260, 240, 305, .35, 1]]))
        self.assertEqual(filter_base(raw, .3, SurveySettings(), False).boxes.cls.tolist(), [2, 1])
        self.assertEqual(len(filter_base(raw, .3, self.settings, False).boxes), 0)

    def test_full_frame_recovery_requires_three_frames(self):
        from src.detector import GuardrailVideoTracker
        from unittest.mock import Mock
        frame = self.frame[:180, :320]
        model = Mock()
        model.predict.side_effect = lambda **kw: [
            Results(frame, "road", {0: "Guardrail"}, boxes=torch.tensor([[0, 90, 115, 115, .16, 0]]))]
        tracker = GuardrailVideoTracker(model, SurveySettings(recover_rails=True))
        results = [tracker.track(frame, None, .30, 960) for _ in range(4)]
        self.assertEqual([len(raw.boxes) for raw, _ in results], [0, 0, 1, 1])
        self.assertAlmostEqual(model.predict.call_args.kwargs["conf"], .14)
        self.assertEqual(len(results[-1][1].boxes), 1)

    def test_memory_scales_with_fps(self):
        self.assertEqual(self.settings.buffer_frames(30), 60)
        self.assertEqual(self.settings.buffer_frames(60), 120)
        with self.assertRaises(ValueError):
            SurveySettings(rail_confidence=float("nan"))


class ContinuityTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.tracks = {}

    def add(self, key, t, x=.25, cls=2, score=.6):
        path = self.directory / f"original-{key}.jpg"
        path.write_bytes(str(key).encode())
        piece = _Track(t, t+.2)
        piece.classes[cls] = _Evidence(t, score, path, 3)
        ends = piece.paths[cls] = PathEnds()
        for dt in [0, .1, .2]:
            ends.observe(Sample(t+dt, x, .6, .30 if cls == 1 else .05, .15))
        self.tracks[key] = piece

    def groups(self, **kwargs):
        return list(candidate_groups(self.tracks, SurveySettings(**kwargs)))

    def test_chain_keeps_best_evidence_and_audit_ids(self):
        self.add(4, 0)
        self.add(12, .5, score=.9)
        self.add(16, 1.)
        self.assertEqual(self.groups(stitch=False), [[4], [12], [16]])
        rows = _finalize_candidates(self.tracks, self.directory)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].hits, 9)
        self.assertEqual(rows[0].evidence_path.read_bytes(), b"12")
        self.assertEqual(rows[0].last_seen_s, 1.2)
        data = inventory_csv(rows)
        self.assertEqual(next(csv.DictReader(StringIO(data)))["source_track_ids"], "4|12|16")
        path = self.directory / "asset_candidates.csv"
        path.write_text(data)
        self.assertEqual(read_saved_candidates(path)[0].source_track_ids, (4, 12, 16))

    def test_reject_competing_neighbours_and_simultaneous_detections(self):
        self.add(1, 0)
        self.add(2, .5)
        self.add(3, .5, .26)
        self.assertEqual(self.groups(), [[1], [2], [3]])

    def test_different_classes_positions_and_long_gaps(self):
        self.add(1, 0)
        self.add(2, .5, .6)
        self.add(3, .6, cls=3)
        self.add(4, 4.)
        self.assertEqual(self.groups(), [[1], [2], [3], [4]])

    def test_rail_join_is_side_and_time_specific(self):
        self.add(1, 0, .2, 1)
        self.add(2, .7, .23, 1)
        self.add(3, .7, .8, 1)
        self.add(4, 3, .2, 1)
        self.assertEqual(self.groups(), [[1, 2], [3], [4]])
