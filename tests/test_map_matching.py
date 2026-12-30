"""Exercise matching and playback geometry without a network dependency."""

import unittest
from unittest.mock import patch

from src.gps import RoutePoint, parse_sample
from src.journey_map import _raw_route
from src.map_matching import cumulative_distances, decode_match, match_route


def point(second, longitude):
    return RoutePoint("dashcam.mp4", second * 30, second, 12.34, longitude, 40, None, None, None, False, "")


class MapMatchingTest(unittest.TestCase):
    def test_overlay_punctuation_repair_requires_context(self):
        sample = parse_sample("clip", 0, 0, "029KM/H Nº17 5224 Ex73-5384 F7N")
        self.assertEqual((sample.latitude, sample.longitude), (17.5224, 73.5384))
        self.assertNotEqual(parse_sample("clip", 0, 0, "Nº17 5224 Ex73-5384").status, "ok")

    def test_fallback_has_timestamps_and_never_bridges_large_gap(self):
        data = _raw_route([*self.points, point(65, 45.674)])
        legs = [f["properties"] for f in data["features"] if f["geometry"]["type"] == "LineString"]
        self.assertEqual([(p["start"], p["end"]) for p in legs], [(0, 5), (5, 10)])
        self.assertGreater(legs[0]["cumulative"][-1], 0)

    def setUp(self):
        self.points = [point(0, 45.67), point(5, 45.671), point(10, 45.672)]
        self.curve = [(45.67, 12.34), (45.6704, 12.3402), (45.671, 12.34)]
        self.response = {
            "code": "Ok", "tracepoints": [
                {"matchings_index": 0, "waypoint_index": index, "location": [fix.longitude, fix.latitude]}
                for index, fix in enumerate(self.points)
            ],
            "matchings": [{"confidence": 0.94, "legs": [
                {"distance": 115, "steps": [{"geometry": {"coordinates": self.curve}}]},
                {"distance": 110, "steps": [{"geometry": {"coordinates": [(45.671, 12.34), (45.672, 12.34)]}}]},
            ]}],
        }

    def test_leg_retains_road_curvature_and_video_timing(self):
        legs, fixes = decode_match(self.points, self.response)
        self.assertEqual([(leg.start_s, leg.end_s) for leg in legs], [(0, 5), (5, 10)])
        self.assertEqual(legs[0].coordinates, tuple(self.curve))
        self.assertGreater(cumulative_distances(legs[0].coordinates)[1], 0)
        self.assertEqual(fixes[0].confidence, 0.94)
        self.assertEqual(fixes[0].matched, (45.67, 12.34))

    def test_unmatched_middle_fix_does_not_create_a_leg(self):
        self.response["tracepoints"][1] = None
        legs, fixes = decode_match(self.points, self.response)
        self.assertEqual(legs, [])
        self.assertEqual([fix.time_s for fix in fixes], [0, 10])

    def test_low_confidence_and_nonlocal_configuration_remain_unmatched(self):
        self.response["matchings"][0]["confidence"] = 0.05
        self.assertEqual(decode_match(self.points, self.response), ([], []))
        with patch.dict("os.environ", {"DASHCAM_OSRM_URL": "https://routing.example.com"}):
            self.assertEqual(match_route(self.points).status, "Local OSRM configuration needed")


if __name__ == "__main__":
    unittest.main()
