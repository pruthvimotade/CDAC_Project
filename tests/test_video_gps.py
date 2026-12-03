"""Exercise GPS sources and coordinate layouts used by the dashboard."""

import unittest
from pathlib import Path
from unittest.mock import patch

from src.gps import parse_sample
from src.video_gps import _embedded_readings, read_video_gps


class VideoGpsTest(unittest.TestCase):
    def test_common_decimal_overlay_labels(self):
        for text, expected in (
            ("Lat: 12.3401 Lon: -45.6701", (12.3401, -45.6701)),
            ("12.3401 N 45.6701 E", (12.3401, 45.6701)),
            ("GPS: -12.3401, 45.6701", (-12.3401, 45.6701)),
        ):
            with self.subTest(text=text):
                sample = parse_sample("video.mp4", 0, 0, text)
                self.assertEqual(sample.status, "ok")
                self.assertEqual((sample.latitude, sample.longitude), expected)
        self.assertEqual(parse_sample("video.mp4", 0, 0, "2026 12.3401 45.6701").status, "unreadable")

    def test_embedded_gps_is_sorted_by_video_time_and_ignores_static_tags(self):
        tags = {
            "Main:GPSLatitude": -50, "Main:GPSLongitude": 27,
            "2:SampleTime": 2.0, "2:GPSLatitude": 12.3404, "2:GPSLongitude": 45.6701,
            "1:SampleTime": "1.0", "1:GPSLatitude": 12.3401, "1:GPSLongitude": 45.6701,
            "3:SampleTime": 3.0, "3:GPSLatitude": 0, "3:GPSLongitude": 0,
        }
        samples = _embedded_readings(tags, "dashcam.mp4", 30)
        self.assertEqual([sample.frame_number for sample in samples], [30, 60])
        self.assertEqual(samples[0].latitude, 12.3401)

        with patch("src.video_gps._read_embedded", return_value=samples), patch("src.video_gps.sample_video") as overlay:
            extracted, label = read_video_gps(Path("dashcam.mp4"))
        self.assertEqual((extracted, label), (samples, "Embedded dashcam GPS"))
        overlay.assert_not_called()

    def test_an_unreadable_standard_overlay_tries_the_general_reader(self):
        standard = [parse_sample("dashcam.mp4", 0, 0, "")]
        alternate = [parse_sample("dashcam.mp4", 0, 0, "GPS: 12.3401, 45.6701")]
        with patch("src.video_gps._read_embedded", return_value=[]), \
             patch("src.video_gps.sample_video", return_value=(standard, {})), \
             patch("src.video_gps._read_other_overlay", return_value=alternate):
            self.assertEqual(read_video_gps(Path("dashcam.mp4")), (alternate, "Dashcam overlay"))


if __name__ == "__main__":
    unittest.main()
