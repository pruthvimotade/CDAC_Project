"""Focused tests for dashcam GPS parsing and route setup."""

import unittest

from src.gps import build_route, haversine_m, parse_sample, summarize_route


class GpsTest(unittest.TestCase):
    @staticmethod
    def sample(second: int, text: str):
        return parse_sample("dashcam.mp4", second * 30, float(second), text)

    def test_parses_cardinal_coordinates_and_speed(self):
        sample = self.sample(2, "059KM/H N:12.3401 E:45.6701 F7N Elite")
        self.assertEqual(sample.status, "ok")
        self.assertEqual((sample.latitude, sample.longitude, sample.speed_kmh), (12.3401, 45.6701, 59.0))
        self.assertEqual((sample.source_video, sample.frame_number, sample.elapsed_seconds), ("dashcam.mp4", 60, 2.0))

    def test_parses_ocr_spacing_and_southern_western_hemispheres(self):
        sample = self.sample(1, "061 K M / H  s : 12 , 3401,\nw ; 45 . 6701")
        self.assertEqual((sample.latitude, sample.longitude, sample.speed_kmh), (-12.3401, -45.6701, 61.0))
        self.assertEqual(sample.status, "ok")

    def test_invalid_readings_keep_diagnostics(self):
        sample = self.sample(0, "059KM/H N:91.5213 E:145.6701")
        self.assertEqual(sample.status, "invalid")
        self.assertIsNone(sample.latitude)
        self.assertIn("latitude outside valid range", sample.diagnostic)
        self.assertEqual(self.sample(0, "N:-12.3401 E:45.6701").status, "invalid")
        self.assertEqual(self.sample(0, "N:12.3401 E:182.0000").status, "invalid")
        self.assertEqual(self.sample(0, "N:12.3401 N:12.3402 E:45.6701").status, "invalid")

    def test_unreadable_sample_keeps_raw_text_and_available_parts(self):
        raw = "059KM/H N:12.3401 E:4X6701"
        sample = self.sample(2, raw)
        self.assertEqual(sample.status, "unreadable")
        self.assertEqual(sample.raw_text, raw)
        self.assertEqual(sample.latitude, 12.3401)
        self.assertIsNone(sample.longitude)
        self.assertEqual(sample.speed_kmh, 59.0)
        self.assertEqual(self.sample(0, "").status, "unreadable")

    def test_missing_speed_does_not_drop_coordinates(self):
        sample = self.sample(1, "N:12.3401 E:45.6701")
        self.assertEqual(sample.status, "ok")
        self.assertIsNone(sample.speed_kmh)
        self.assertIn("speed unreadable", sample.diagnostic)
        self.assertEqual(len(build_route([sample])), 1)

    def test_runs_keep_first_sample_and_a_later_return_to_the_same_position(self):
        samples = [
            self.sample(0, "059KM/H N:12.3401 E:45.6701"),
            self.sample(1, "060KM/H N:12.3401 E:45.6701"),
            self.sample(2, ""),
            self.sample(3, "061KM/H N:12.3401 E:45.6701"),
            self.sample(4, "062KM/H N:12.3408 E:45.6702"),
            self.sample(5, "063KM/H N:12.3401 E:45.6701"),
        ]
        route = build_route(samples, max_travel_speed_kmh=500)
        self.assertEqual([point.frame_number for point in route], [0, 120, 150])
        self.assertEqual([point.speed_kmh for point in route], [59.0, 62.0, 63.0])
        stats = summarize_route(samples, route)
        self.assertEqual(stats["attempted_samples"], 6)
        self.assertEqual(stats["parsed_samples"], 5)
        self.assertEqual(stats["unreadable_samples"], 1)
        self.assertEqual(stats["retained_positions"], 3)
        self.assertEqual(stats["distinct_positions"], 2)
        self.assertEqual(stats["median_update_interval_s"], 2.5)
        distance = haversine_m((12.3401, 45.6701), (12.3408, 45.6702))
        self.assertAlmostEqual(stats["route_length_m"], 2 * distance)

    def test_suspicious_jumps_are_flagged_and_retained(self):
        samples = [self.sample(0, "N:12.3401 E:45.6701"), self.sample(1, "N:13.3401 E:45.6701")]
        route = build_route(samples)
        self.assertEqual(len(route), 2)
        self.assertFalse(route[0].suspicious_jump)
        self.assertTrue(route[1].suspicious_jump)
        self.assertIn("segment exceeds", route[1].jump_reason)
        self.assertIn("implied speed exceeds", route[1].jump_reason)
        stats = summarize_route(samples, route)
        self.assertEqual(stats["suspicious_jumps"], 1)
        self.assertAlmostEqual(stats["route_length_m"], 111194.9266, places=3)

    def test_missing_samples_have_no_route_or_endpoints(self):
        samples = [self.sample(0, ""), self.sample(1, "N:100.0000 E:12.5000")]
        route = build_route(samples)
        self.assertEqual(route, [])
        stats = summarize_route(samples, route)
        self.assertEqual(stats["unreadable_samples"], 1)
        self.assertEqual(stats["invalid_samples"], 1)
        self.assertEqual(stats["route_length_m"], 0)
        self.assertIsNone(stats["start"])
        self.assertIsNone(stats["end"])
