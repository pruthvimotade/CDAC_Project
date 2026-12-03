"""Exercise video sampling and GPS exports with controlled OCR responses."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from extract_gps import crop_pixels, extract_gps


class ExtractGpsTest(unittest.TestCase):
    def test_samples_source_frames_and_keeps_unreadable_row(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / "clip.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 12, (96, 64))
            if not writer.isOpened():
                self.skipTest("OpenCV cannot write the MJPEG test clip")
            try:
                for index in range(26):
                    writer.write(np.full((64, 96, 3), index, dtype=np.uint8))
            finally:
                writer.release()

            readings = [
                "059KM/H N:12.3401 E:45.6701 F7N Elite",
                "",
                "061KM/H N:12.3407 E:45.6705 F7N Elite",
            ]
            output = root / "run"
            with patch("extract_gps.read_overlay_text", side_effect=readings) as ocr:
                stats = extract_gps(video, output, crop=(0, 0.5, 0.5, 1))

            self.assertEqual(ocr.call_count, 3)
            self.assertEqual(ocr.call_args.args[0].shape, (32, 48, 3))
            self.assertEqual(stats["attempted_samples"], 3)
            self.assertEqual(stats["parsed_samples"], 2)
            self.assertEqual(stats["unreadable_samples"], 1)
            self.assertEqual(stats["frames_grabbed"], 26)
            self.assertEqual(stats["retained_positions"], 2)
            with (output / "gps_samples.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["source_video"] for row in rows], ["clip.avi"] * 3)
            self.assertEqual([int(row["frame_number"]) for row in rows], [0, 12, 24])
            self.assertEqual([float(row["elapsed_seconds"]) for row in rows], [0, 1, 2])
            self.assertEqual(rows[1]["status"], "unreadable")
            self.assertEqual(rows[1]["latitude"], "")
            self.assertEqual(float(rows[0]["speed_kmh"]), 59.0)
            with (output / "gps_route.csv").open(newline="") as handle:
                route = list(csv.DictReader(handle))
            self.assertEqual([int(row["frame_number"]) for row in route], [0, 24])
            self.assertEqual(json.loads((output / "gps_summary.json").read_text()), stats)

    def test_crop_validates_bounds_and_reproduces_reference_pixels(self):
        bounds = (42 / 2560, 1338 / 1440, 1020 / 2560, 1388 / 1440)
        self.assertEqual(crop_pixels(bounds, 2560, 1440), (42, 1338, 1020, 1388))
        with self.assertRaisesRegex(ValueError, "Crop must satisfy"):
            crop_pixels((0.5, 0, 0.4, 1), 2560, 1440)


if __name__ == "__main__":
    unittest.main()
