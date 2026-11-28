import csv
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from config.config import CLASS_NAMES
from src.evaluation import main, reference_counts
from src.inventory import AssetCandidate, CandidateReview, inventory_csv


class EvaluationTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = self.enterContext(TemporaryDirectory())
        self.inventory_path = Path(directory) / "candidates.csv"
        self.manual_path = Path(directory) / "manual_counts.csv"
        candidates = [
            AssetCandidate("asset-1", "Light Pole", 1, 0, 2, 1, 0.8, 3, Path("asset-1.jpg")),
            AssetCandidate("asset-2", "Light Pole", 2, 0, 2, 1, 0.8, 3, Path("asset-2.jpg")),
            AssetCandidate("asset-3", "Zebra Crossing", 3, 0, 2, 1, 0.8, 3, Path("asset-3.jpg")),
        ]
        reviews = {
            "asset-1": CandidateReview("confirmed", "Guardrail"),
            "asset-2": CandidateReview("excluded", reason="Duplicate"),
        }
        self.inventory_path.write_text(inventory_csv(candidates, reviews), encoding="utf-8")
        self.manual_rows = ["class_name,count", "Light Pole,1", "Guardrail,1", "Zebra Crossing,2", "Speed Breaker,0"]
        self._write_manual(self.manual_rows)

    def _write_manual(self, rows: list[str]) -> None:
        self.manual_path.write_text("\n".join(rows) + "\n", encoding="utf-8-sig")

    def _compare(self, *options: str) -> dict[str, list[int]]:
        output = StringIO()
        with redirect_stdout(output):
            main([str(self.inventory_path), str(self.manual_path), *options])
        rows = csv.DictReader(StringIO(output.getvalue()))
        return {
            row["class_name"]: [
                int(row[column])
                for column in ("predicted_count", "reference_count", "signed_difference", "absolute_difference")
            ]
            for row in rows
        }

    def test_baseline_counts_every_candidate_by_original_class(self) -> None:
        comparison = self._compare()
        self.assertEqual(list(comparison), list(CLASS_NAMES.values()))
        self.assertEqual(comparison["Light Pole"], [2, 1, 1, 1])
        self.assertEqual(comparison["Zebra Crossing"], [1, 2, -1, 1])
        self.assertEqual(comparison["Speed Breaker"], [0, 0, 0, 0])

    def test_confirmed_counts_use_class_corrections(self) -> None:
        comparison = self._compare("--confirmed-only")
        self.assertEqual(comparison["Guardrail"], [1, 1, 0, 0])
        self.assertEqual(comparison["Light Pole"], [0, 1, -1, 1])
        self.assertEqual(comparison["Zebra Crossing"], [0, 2, -2, 2])

    def test_manual_counts_reject_missing_duplicate_unknown_and_invalid_rows(self) -> None:
        valid = self.manual_rows
        invalid_cases = (
            (valid[:-1], "no manual count for: Speed Breaker"),
            (valid + ["Light Pole,3"], "repeats asset class"),
            (valid + ["Traffic Sign,3"], "unknown asset class"),
            (valid[:-1] + ["Speed Breaker,-1"], "nonnegative integer"),
            (valid[:-1] + ["Speed Breaker,1.0"], "nonnegative integer"),
        )
        for rows, message in invalid_cases:
            with self.subTest(rows=rows):
                self._write_manual(rows)
                with self.assertRaisesRegex(ValueError, message):
                    reference_counts(self.manual_path)

    def test_malformed_inventory_reports_required_columns(self) -> None:
        self.inventory_path.write_text("class_name\nLight Pole\n", encoding="utf-8")
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as error:
            main([str(self.inventory_path), str(self.manual_path)])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("missing CSV columns: detected_class", errors.getvalue())
