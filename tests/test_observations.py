"""Check route placement, map categories and review synchronization."""

import json
import unittest
from pathlib import Path

from src.asset_placement import AssetPlacement, PlacementEvidence
from src.gps import RoutePoint, parse_sample
from src.inventory import AssetCandidate, CandidateReview
from src.observations import map_observations
from src.route_map import make_route_deck


def track(key, time, class_name="Light Pole", placement=None):
    return AssetCandidate(f"T{key}", class_name, key, max(time - 1, 0), time + 1, time,
                          .81, 6, Path(f"evidence/T{key}.jpg"), placement)


def sample(time, latitude):
    return parse_sample("dashcam.mp4", time * 30, float(time), f"N:{latitude:.4f} E:45.6701")


def point(time, latitude, *, flagged=False):
    return RoutePoint("dashcam.mp4", time * 30, time, latitude, 45.6701, None, None, None, None, flagged, "")


class ObservationTest(unittest.TestCase):
    def setUp(self):
        self.route = [point(0, 12.3401), point(5, 12.3408)]
        self.samples = [sample(0, 12.3401), sample(4, 12.3401), sample(5, 12.3408), sample(12, 12.3408)]

    def test_encounter_is_interpolated_and_repeated_endpoint_stays_available(self):
        asset = track(1, 2, placement=AssetPlacement(3, "right"))
        observations = map_observations([asset, track(2, 12.4)], {}, self.route, self.samples)
        self.assertAlmostEqual(observations[0].route_coordinates[1], 12.34052)
        self.assertEqual(observations[0].road_side, "right")
        self.assertEqual(observations[0].heading, (0, 1))
        self.assertEqual(observations[1].route_coordinates, (45.6701, 12.3408))

    def test_excluded_and_guardrails_are_omitted_and_corrections_sync(self):
        candidates = [track(1, 0), track(2, 4), track(3, 4, "Guardrail"), track(4, 4, "Guardrail")]
        reviews = {
            "T1": CandidateReview("excluded", reason="duplicate"),
            "T2": CandidateReview("confirmed", "Guardrail"),
            "T4": CandidateReview("confirmed", "Speed Breaker"),
        }
        observations = map_observations(candidates, reviews, self.route, self.samples)
        self.assertEqual([(item.candidate.track_id, item.class_name) for item in observations], [(4, "Speed Breaker")])
        self.assertIsNotNone(observations[0].route_coordinates)

    def test_rejects_distant_readings_and_does_not_bridge_flagged_segments(self):
        route = [point(0, 12.3401), point(12, 12.3408, flagged=True)]
        samples = [sample(0, 12.3401), sample(12, 12.3408), sample(15, 12.3408)]
        for route_input, samples_input, timestamp in (
            (route, samples, 12), (route, samples, 6), ([], [], 0), (self.route, self.samples, 14),
        ):
            with self.subTest(timestamp=timestamp):
                [observation] = map_observations([track(1, timestamp)], {}, route_input, samples_input)
                self.assertIsNone(observation.route_coordinates)

    def test_symbols_stay_distinct_and_poles_are_shown_on_their_detected_side(self):
        tracks = [
            track(1, .1, placement=AssetPlacement(.1, "left")),
            track(2, .15, placement=AssetPlacement(.15, "left")),
            track(3, .2, placement=AssetPlacement(.2, "right")),
            track(4, 2, "Speed Breaker", AssetPlacement(2)),
            track(5, 4, "Zebra Crossing", AssetPlacement(4)),
            track(6, 3, "Guardrail"),
        ]
        observations = map_observations(tracks, {}, self.route, self.samples)
        deck = json.loads(make_route_deck(self.route, observations).to_json())
        layer = next(layer for layer in deck["layers"] if layer["id"] == "gps-asset-observations")
        self.assertEqual(layer["@@type"], "IconLayer")
        markers = {marker["label"]: marker for marker in layer["data"]}
        self.assertEqual(sum(marker["track_count"] for marker in markers.values()), 5)
        left = markers["Light Pole × 2"]
        right = markers["Light Pole"]
        self.assertLess(left["position"][0], left["anchor"][0])
        self.assertGreater(right["position"][0], right["anchor"][0])
        self.assertIn("Left of travel", left["details"])
        self.assertIn("Right of travel", right["details"])
        self.assertEqual(markers["Speed Breaker"]["position"], markers["Speed Breaker"]["anchor"])
        self.assertNotEqual(markers["Speed Breaker"]["icon"], markers["Zebra Crossing"]["icon"])

        tilted = json.loads(make_route_deck(self.route, observations, tilted=True).to_json())
        raised = next(layer["data"] for layer in tilted["layers"] if layer["id"] == "gps-raised-pins")
        self.assertTrue(all(marker["position"][:2] == marker["ground"] and marker["position"][2] > 0 for marker in raised))
        self.assertEqual([marker["ground"] for marker in raised], [marker["position"] for marker in layer["data"]])


class PlacementEvidenceTest(unittest.TestCase):
    def test_near_pole_uses_bottom_of_the_box_and_agreement_across_frames(self):
        evidence = PlacementEvidence()
        for time, box in enumerate(([80, 60, 140, 510], [65, 20, 130, 690], [30, 0, 110, 750])):
            evidence.observe("Light Pole", box, time, 1000, 800)
        self.assertEqual(evidence.estimate(), AssetPlacement(2, "left"))
        evidence.observe("Light Pole", [900, 0, 990, 760], 3, 1000, 800)
        self.assertEqual(evidence.estimate(), AssetPlacement(3, "unknown"))

    def test_road_marking_must_approach_the_driven_lane(self):
        evidence = PlacementEvidence()
        evidence.observe("Zebra Crossing", [700, 600, 900, 780], 3, 1000, 800)
        self.assertIsNone(evidence.estimate())
        evidence.observe("Zebra Crossing", [300, 600, 750, 760], 4, 1000, 800)
        self.assertEqual(evidence.estimate(), AssetPlacement(4))


if __name__ == "__main__":
    unittest.main()
