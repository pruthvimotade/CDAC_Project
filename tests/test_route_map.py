"""Verify that the map reads camera-route exports and preserves route order."""

import json
import unittest
from base64 import b64decode

from src.place_names import PlaceName, nearby_place
from src.route_map import make_route_deck, read_route_csv

_HEADER = "source_video,frame_number,elapsed_seconds,latitude,longitude,speed_kmh,suspicious_jump\n"
_START = "dashcam.mp4,0,0,12.3401,45.6701,59,False\n"
_MIDDLE = "dashcam.mp4,150,5,12.3408,45.6703,,False\n"
_END = "dashcam.mp4,300,10,12.3414,45.6708,62,True\n"


class RouteMapTest(unittest.TestCase):
    def test_reference_schema_preserves_optional_speed_and_jump_flags(self):
        route = read_route_csv(_HEADER + _START + _MIDDLE + _END)
        self.assertEqual([point.elapsed_seconds for point in route], [0, 5, 10])
        self.assertEqual([point.speed_kmh for point in route], [59, None, 62])
        self.assertEqual([point.suspicious_jump for point in route], [False, False, True])
        self.assertAlmostEqual(route[1].distance_from_previous_m, 80.81, places=2)

    def test_map_preserves_longitude_latitude_order_and_endpoints(self):
        route = read_route_csv(_HEADER + _START + _MIDDLE + _END)
        deck = json.loads(make_route_deck(route).to_json())
        grid, road, segments, arrows, points, labels = deck["layers"]
        self.assertEqual(grid["id"], "gps-coordinate-grid")
        self.assertTrue(grid["data"])
        self.assertEqual(road["id"], "gps-road-outline")
        self.assertEqual(segments["data"][0]["path"], [[45.6701, 12.3401], [45.6703, 12.3408]])
        self.assertNotEqual(segments["data"][0]["color"], segments["data"][1]["color"])
        self.assertEqual(segments["widthUnits"], "pixels")
        self.assertEqual(points["radiusUnits"], "pixels")
        self.assertEqual(len(arrows["data"]), 1)
        self.assertGreater(arrows["data"][0]["path"][1][0], arrows["data"][0]["path"][0][0])
        self.assertIn("Displayed speed: Unavailable", points["data"][1]["details"])
        self.assertEqual([point["label"] for point in labels["data"]], ["Start", "Finish"])
        self.assertIsNone(deck.get("mapProvider"))
        self.assertTrue(deck["mapStyle"].startswith("data:application/json;base64,"))
        self.assertEqual(json.loads(b64decode(deck["mapStyle"].split(",", 1)[1]))["sources"], {})

    def test_locality_labels_and_pitched_view_use_the_same_route(self):
        route = read_route_csv(_HEADER + _START + _MIDDLE)
        locality = PlaceName("Example Village", 12.3401, 45.67015)
        far = PlaceName("Distant City", 14, 48, priority=4)
        places = [far, locality]
        self.assertEqual(nearby_place([45.6701, 12.3401], places), locality)
        self.assertIsNone(nearby_place([45.6701, 12.3401], [far]))

        deck = json.loads(make_route_deck(route, places=places, tilted=True).to_json())
        self.assertGreater(deck["initialViewState"]["pitch"], 0)
        layers = {layer["id"]: layer for layer in deck["layers"]}
        self.assertEqual([row["label"] for row in layers["gps-place-labels"]["data"]], ["Example Village"])
        self.assertIn("Near Example Village", layers["gps-endpoint-labels"]["data"][0]["details"])
        self.assertEqual(layers["gps-route-path"]["data"][0]["path"][0], [45.6701, 12.3401])

    def test_rejects_missing_columns_and_malformed_values(self):
        for data, error in (
            ("latitude,longitude\n18,73\n", "Missing route columns"),
            (_HEADER + _START.replace("12.3401", "98.5213"), "outside its valid range"),
            (_HEADER + _START.replace("12.3401", "abcx"), "malformed value"),
            (_HEADER, "no retained GPS positions"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                read_route_csv(data)

    def test_rejects_mixed_videos_and_reordered_rows(self):
        with self.assertRaisesRegex(ValueError, "one source video"):
            read_route_csv(_HEADER + _START + _MIDDLE.replace("dashcam.mp4", "other.mp4"))
        with self.assertRaisesRegex(ValueError, "frame and time order"):
            read_route_csv(_HEADER + _MIDDLE + _START)


if __name__ == "__main__":
    unittest.main()
