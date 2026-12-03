"""Ensure a single survey drives detection and GPS from the same video."""

import io
import unittest
from pathlib import Path
from unittest.mock import patch

from app import run_survey
from src.gps import parse_sample
from src.video_processor import VideoResult


class TestVideo(io.BytesIO):
    name = "dashcam.mp4"
    file_id = "fixture"


class AutomaticSurveyTest(unittest.TestCase):
    def test_gps_uses_same_staged_file_and_keeps_cleaned_results(self):
        def detect(source, output, **kwargs):
            self.assertEqual(source.read_bytes(), b"video")
            return VideoResult(output / "roadside_annotated.mp4", [], {}, 30, 30.0, 960)

        def gps(source, *, interval_s):
            self.assertEqual(source.read_bytes(), b"video")
            self.assertEqual(interval_s, 1.0)
            return [parse_sample(source.name, 0, 0, "N:12.3401 E:45.6701")], "Dashcam overlay"

        with patch("app.process_video", side_effect=detect) as detect_mock, \
                patch("app.read_video_gps", side_effect=gps) as gps_mock, \
                patch("app.st.progress"), patch("app.st.empty"):
            run = run_survey(TestVideo(b"video"), .30)
        self.addCleanup(run.directory.cleanup)
        self.assertEqual(detect_mock.call_args.args[0], gps_mock.call_args.args[0])
        self.assertEqual(len(run.route), 1)
        self.assertFalse((Path(run.directory.name) / "source.mp4").exists())

    def test_gps_error_does_not_discard_detections(self):
        result = VideoResult(Path("roadside_annotated.mp4"), [], {}, 30, 30.0, 960)
        with patch("app.process_video", return_value=result), patch("app.read_video_gps", side_effect=ValueError("GPS")), \
                patch("app.st.progress"), patch("app.st.empty"), self.assertLogs("app", level="ERROR"):
            run = run_survey(TestVideo(b"video"), .30)
        self.addCleanup(run.directory.cleanup)
        self.assertIs(run.result, result)
        self.assertEqual(run.route, [])
