import csv
import unittest
from io import StringIO
from pathlib import Path

from config.config import CLASS_NAMES
from src.inventory import (
    INVENTORY_COLUMNS,
    PLACEMENT_COLUMNS,
    AssetCandidate,
    CandidateReview,
    inventory_counts,
    inventory_csv,
    inventory_status_counts,
)


def make_candidate(candidate_id: str, class_name: str, track_id: int) -> AssetCandidate:
    return AssetCandidate(
        candidate_id=candidate_id,
        class_name=class_name,
        track_id=track_id,
        first_seen_s=0.5,
        last_seen_s=2.5,
        best_time_s=1.5,
        confidence=0.8123,
        hits=5,
        evidence_path=Path(f"/survey/evidence/{candidate_id}.jpg"),
    )


class InventoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = [
            make_candidate("asset-1", "Light Pole", 1),
            make_candidate("asset-2", "Guardrail", 2),
            make_candidate("asset-3", "Guardrail", 3),
        ]
        self.reviews = {
            "asset-1": CandidateReview("confirmed", "Guardrail"),
            "asset-2": CandidateReview("excluded", reason='Duplicate, "asset-1"'),
        }

    def test_counts_by_effective_class_and_status(self) -> None:
        counts = inventory_status_counts(self.candidates, self.reviews)
        self.assertEqual(list(counts), list(CLASS_NAMES.values()))
        self.assertEqual(counts["Guardrail"], {"pending": 1, "confirmed": 1, "excluded": 1})
        self.assertEqual(counts["Light Pole"], {"pending": 0, "confirmed": 0, "excluded": 0})
        self.assertEqual(inventory_counts(self.candidates, self.reviews)["Guardrail"], 2)
        confirmed = inventory_counts(self.candidates, self.reviews, confirmed_only=True)
        self.assertEqual(confirmed, {name: int(name == "Guardrail") for name in CLASS_NAMES.values()})

    def test_csv_supports_audit_and_confirmed_exports(self) -> None:
        full_rows = list(csv.DictReader(StringIO(inventory_csv(self.candidates, self.reviews))))
        self.assertEqual([row["review_status"] for row in full_rows], ["confirmed", "excluded", "pending"])
        self.assertEqual(full_rows[1]["review_note"], 'Duplicate, "asset-1"')

        confirmed_csv = inventory_csv(self.candidates, self.reviews, confirmed_only=True)
        rows = list(csv.DictReader(StringIO(confirmed_csv)))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["class_name"], "Guardrail")
        self.assertEqual(rows[0]["detected_class"], "Light Pole")
        self.assertEqual(rows[0]["detection_confidence"], "0.8123")
        self.assertEqual(rows[0]["best_time_s"], "1.500")
        self.assertEqual(rows[0]["evidence_path"], "evidence/asset-1.jpg")

    def test_empty_export_has_the_inventory_header(self) -> None:
        rows = list(csv.reader(StringIO(inventory_csv([], confirmed_only=True))))
        self.assertEqual(rows, [list(INVENTORY_COLUMNS + PLACEMENT_COLUMNS)])

    def test_invalid_review_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown review status"):
            CandidateReview("invalid")
        with self.assertRaisesRegex(ValueError, "Unknown asset class"):
            CandidateReview("confirmed", "Untrained Class")
