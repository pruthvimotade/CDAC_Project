import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from src.video_processor import _ffmpeg_path, make_video_preview, process_video


class TensorDouble:
    def __init__(self, values):
        self.values = values

    def int(self):
        return self

    def tolist(self):
        return self.values


class BoxDouble:
    def __init__(self, class_id, confidence, track_id):
        self.cls = TensorDouble([class_id])
        self.conf = TensorDouble([confidence])
        self.id = None if track_id is None else TensorDouble([track_id])
        self.xyxy = TensorDouble([[4, 4, 40, 40]])

    def __len__(self):
        return 1


class DetectorDouble:
    def __init__(self):
        self.image_sizes = []
        # A single high-confidence switch should not replace the track's recurring class.
        self.boxes = iter([
            BoxDouble(2, 0.65, 1),
            BoxDouble(1, 0.98, 1),
            BoxDouble(2, 0.75, 1),
            BoxDouble(0, 0.70, None),
        ])

    def track(self, *, source, imgsz, **kwargs):
        self.image_sizes.append(imgsz)
        return [SimpleNamespace(boxes=next(self.boxes), plot=lambda: source)]


class VideoProcessorTest(unittest.TestCase):
    def setUp(self):
        self.guardrail_loader = self.enterContext(patch("src.video_processor.load_guardrail_model", return_value=None))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.input_path = self.directory / "dashcam.avi"
        self._make_input()

    def _make_input(self, width=64, height=48, fps=10, frame_count=4):
        writer = cv2.VideoWriter(
            str(self.input_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
        )
        self.assertTrue(writer.isOpened())
        try:
            for frame in range(frame_count):
                writer.write(np.full((height, width, 3), frame * 30 % 256, dtype=np.uint8))
        finally:
            writer.release()

    def _require_h264(self):
        if _ffmpeg_path() is None:
            codec_probe = cv2.VideoWriter(
                str(self.directory / "codec-test.mp4"),
                cv2.VideoWriter_fourcc(*"avc1"), 10, (64, 48)
            )
            codec_available = codec_probe.isOpened()
            codec_probe.release()
            if not codec_available:
                self.skipTest("No H.264 encoder installed")

    def test_specialist_keeps_both_rails_and_preserves_other_classes(self):
        import torch
        from ultralytics.engine.results import Results

        from config.config import CLASS_NAMES

        self._require_h264()
        self.guardrail_loader.return_value = SimpleNamespace(predict=lambda **args: [
            Results(args["source"], "frame", {0: "Guardrail"}, boxes=torch.tensor([
                [4, 20, 18, 35, 0.85, 0],
            ]))
        ])
        callbacks = []

        def track(**args):
            raw = Results(args["source"], "frame", CLASS_NAMES, boxes=torch.tensor([
                [23, 5, 35, 38, 0.85, 2],
                [41, 20, 59, 35, 0.99, 1],
            ]))
            callbacks[0](SimpleNamespace(results=[raw]))
            # The base tracker returns a pole but drops the right guardrail.
            return [Results(args["source"], "frame", CLASS_NAMES, boxes=torch.tensor([
                [23, 5, 35, 38, 1, 0.85, 2],
            ]))]

        base = SimpleNamespace(track=track, add_callback=lambda _, callback: callbacks.append(callback))
        with patch("src.video_processor.load_model", return_value=base):
            result = process_video(self.input_path, self.directory / "combined", image_size=960)

        self.assertEqual(result.frame_counts["Guardrail"], 8)
        self.assertEqual(result.frame_counts["Light Pole"], 4)
        self.assertCountEqual([row.class_name for row in result.candidates], [
            "Light Pole", "Guardrail", "Guardrail"
        ])
        self.assertEqual(len({row.track_id for row in result.candidates}), 3)
        self.assertTrue(result.annotated_path.is_file())

    def test_video_evidence_and_independent_runs(self):
        self._require_h264()
        progress = []
        detectors = [DetectorDouble(), DetectorDouble()]
        with patch("src.video_processor.load_model", side_effect=detectors) as factory:
            first = process_video(
                self.input_path, self.directory / "first",
                progress=lambda frames, total: progress.append((frames, total))
            )
            second = process_video(self.input_path, self.directory / "second", image_size=960)

        self.assertEqual(factory.call_count, 2)
        self.assertEqual((first.image_size, second.image_size), (640, 960))
        self.assertEqual(detectors[0].image_sizes, [640] * 4)
        self.assertEqual(detectors[1].image_sizes, [960] * 4)
        self.assertEqual(progress[-1], (4, 4))
        for result in (first, second):
            self.assertEqual(result.frames_processed, 4)
            self.assertEqual(result.frame_counts, {
                "Zebra Crossing": 1, "Guardrail": 1, "Light Pole": 2, "Speed Breaker": 0
            })
            self.assertEqual(len(result.candidates), 1)
            candidate = result.candidates[0]
            self.assertEqual(candidate.track_id, 1)
            self.assertEqual(candidate.class_name, "Light Pole")
            self.assertEqual(candidate.hits, 2)
            self.assertAlmostEqual(candidate.best_time_s, 0.2)
            self.assertEqual(candidate.evidence_path.parent, result.annotated_path.parent / "evidence")
            self.assertIsNotNone(cv2.imread(str(candidate.evidence_path)))
            self.assertIn(b"avc1", result.annotated_path.read_bytes())

        self.assertNotEqual(first.candidates[0].evidence_path, second.candidates[0].evidence_path)

    def test_processing_failure_cleans_partial_artifacts(self):
        output_dir = self.directory / "failure"
        with patch("src.video_processor.load_model", side_effect=RuntimeError("bad detector")):
            with self.assertRaisesRegex(RuntimeError, "bad detector"):
                process_video(self.input_path, output_dir)
        self.assertEqual(list(output_dir.iterdir()), [])

    def test_preview_uses_a_scaled_sample_without_loading_model(self):
        self._require_h264()
        self._make_input(width=1000, height=50, fps=30, frame_count=250)
        original_bytes = self.input_path.read_bytes()
        output_path = self.directory / "preview.mp4"

        with patch("src.video_processor.load_model") as load_model:
            make_video_preview(self.input_path, output_path)
            load_model.assert_not_called()

        preview = cv2.VideoCapture(str(output_path))
        try:
            self.assertTrue(preview.isOpened())
            self.assertEqual(int(preview.get(cv2.CAP_PROP_FRAME_WIDTH)), 960)
            self.assertEqual(int(preview.get(cv2.CAP_PROP_FRAME_HEIGHT)), 48)
            self.assertAlmostEqual(preview.get(cv2.CAP_PROP_FPS), 15)
            self.assertEqual(int(preview.get(cv2.CAP_PROP_FRAME_COUNT)), 120)
        finally:
            preview.release()

        self.assertIn(b"avc1", output_path.read_bytes())
        with self.assertRaises(FileExistsError):
            make_video_preview(self.input_path, self.input_path)
        self.assertEqual(self.input_path.read_bytes(), original_bytes)

    def test_preview_failure_cleans_the_staged_file(self):
        output_path = self.directory / "preview.mp4"

        @contextmanager
        def broken_encoder(staged_path, width, height, fps):
            staged_path.write_bytes(b"partial preview")

            def write(frame):
                raise RuntimeError("encoder failed")

            yield write

        with patch("src.video_processor._video_encoder", broken_encoder):
            with self.assertRaisesRegex(RuntimeError, "encoder failed"):
                make_video_preview(self.input_path, output_path)

        self.assertFalse(output_path.exists())
        self.assertEqual(list(self.directory.glob(".preview-*")), [])
