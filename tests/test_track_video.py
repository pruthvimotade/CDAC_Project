import csv
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import track_video


class TrackVideoTest(unittest.TestCase):
    def test_folder_keeps_clip_results_separate_and_continues_after_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input"
            output = Path(temp) / "output"
            source.mkdir()
            for filename in ("dashcam.MP4", "dashcam.mov", "notes.txt"):
                (source / filename).touch()

            def process(clip, _, confidence, *, image_size):
                self.assertEqual(confidence, 0.30)
                self.assertEqual(image_size, 960)
                if clip.suffix == ".mov":
                    raise ValueError("Damaged clip")
                return SimpleNamespace(
                    frames_processed=1800,
                    candidates=[SimpleNamespace(class_name="Guardrail")],
                )

            args = ["track_video.py", str(source), "--output-dir", str(output), "--imgsz", "960"]
            with (
                patch("sys.argv", args),
                patch("track_video.process_clip", side_effect=process) as runner,
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                self.assertEqual(track_video.main(), 1)

            calls = runner.call_args_list
            self.assertEqual([call.args[0].name for call in calls], ["dashcam.mov", "dashcam.MP4"])
            self.assertNotEqual(calls[0].args[1], calls[1].args[1])
            with (output / "batch_summary.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[0]["status"], "failed")
            self.assertEqual(rows[0]["error"], "Damaged clip")
            self.assertEqual(rows[1]["status"], "needs_review")
            self.assertEqual(rows[1]["Guardrail"], "1")
            self.assertEqual(rows[1]["frames"], "1800")
