"""Compare the inventory's per-class counts with a manual count for the same clip."""

import argparse
import csv
import sys
from collections.abc import Iterator
from pathlib import Path

from config.config import CLASS_NAMES
from src.inventory import REVIEW_STATUSES


def _rows(path: Path, columns: tuple[str, ...]) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        missing = [column for column in columns if column not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"{path} is missing CSV columns: {', '.join(missing)}")
        for row in reader:
            if any(row[column] is None for column in columns):
                raise ValueError(f"{path}:{reader.line_num} has an incomplete row")
            yield reader.line_num, row


def reference_counts(path: Path) -> dict[str, int]:
    counts = {}
    for line, row in _rows(path, ("class_name", "count")):
        name = row["class_name"].strip()
        if name not in CLASS_NAMES.values():
            raise ValueError(f"{path}:{line} has unknown asset class {name!r}")
        if name in counts:
            raise ValueError(f"{path}:{line} repeats asset class {name!r}")
        raw_count = row["count"].strip()
        if not raw_count.isascii() or not raw_count.isdecimal():
            raise ValueError(f"{path}:{line} count must be a nonnegative integer for {name!r}")
        counts[name] = int(raw_count)
    missing = [name for name in CLASS_NAMES.values() if name not in counts]
    if missing:
        raise ValueError(f"{path} has no manual count for: {', '.join(missing)}")
    return counts


def prediction_counts(path: Path, *, confirmed_only: bool = False) -> dict[str, int]:
    counts = dict.fromkeys(CLASS_NAMES.values(), 0)
    class_column = "class_name" if confirmed_only else "detected_class"
    columns = (class_column, "review_status") if confirmed_only else (class_column,)
    for line, row in _rows(path, columns):
        if confirmed_only:
            status = row["review_status"].strip()
            if status not in REVIEW_STATUSES:
                raise ValueError(f"{path}:{line} has unknown review status {status!r}")
            if status != "confirmed":
                continue
        name = row[class_column].strip()
        if name not in counts:
            raise ValueError(f"{path}:{line} has unknown asset class {name!r}")
        counts[name] += 1
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path, help="CSV exported by the survey app or CLI")
    parser.add_argument("manual_counts", type=Path, help="CSV with class_name,count for all four classes")
    parser.add_argument(
        "--confirmed-only",
        action="store_true",
        help="count only confirmed rows using their reviewed class",
    )
    args = parser.parse_args(argv)
    try:
        reference = reference_counts(args.manual_counts)
        predictions = prediction_counts(args.inventory, confirmed_only=args.confirmed_only)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("class_name", "predicted_count", "reference_count", "signed_difference", "absolute_difference"))
    for name in CLASS_NAMES.values():
        difference = predictions[name] - reference[name]
        writer.writerow((name, predictions[name], reference[name], difference, abs(difference)))


if __name__ == "__main__":
    main()
