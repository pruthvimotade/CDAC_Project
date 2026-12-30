"""Review tracked asset candidates and export the survey inventory."""

import csv
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from io import StringIO
from pathlib import Path, PurePosixPath

from config.config import CLASS_NAMES
from src.asset_placement import AssetPlacement


REVIEW_STATUSES = ("pending", "confirmed", "excluded")
INVENTORY_COLUMNS = (
    "candidate_id",
    "class_name",
    "detected_class",
    "review_status",
    "review_note",
    "track_id",
    "first_seen_s",
    "last_seen_s",
    "best_time_s",
    "detection_confidence",
    "tracked_frames",
    "evidence_path",
)
PLACEMENT_COLUMNS = ("encounter_time_s", "estimated_road_side")


@dataclass(frozen=True)
class AssetCandidate:
    candidate_id: str
    class_name: str
    track_id: int
    first_seen_s: float
    last_seen_s: float
    best_time_s: float
    confidence: float
    hits: int
    evidence_path: Path
    placement: AssetPlacement | None = None
    source_track_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class CandidateReview:
    status: str = "pending"
    class_name: str | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.status not in REVIEW_STATUSES:
            raise ValueError(f"Unknown review status: {self.status}")
        if self.class_name is not None and self.class_name not in CLASS_NAMES.values():
            raise ValueError(f"Unknown asset class: {self.class_name}")


def _reviewed_candidates(
    candidates: Iterable[AssetCandidate],
    reviews: Mapping[str, CandidateReview] | None,
) -> Iterator[tuple[AssetCandidate, CandidateReview, str]]:
    reviews = reviews or {}
    pending = CandidateReview()
    for candidate in candidates:
        review = reviews.get(candidate.candidate_id, pending)
        yield candidate, review, review.class_name or candidate.class_name


def inventory_status_counts(
    candidates: Iterable[AssetCandidate],
    reviews: Mapping[str, CandidateReview] | None = None,
) -> dict[str, dict[str, int]]:
    """Return counts by effective asset class and review status."""
    counts = {name: dict.fromkeys(REVIEW_STATUSES, 0) for name in CLASS_NAMES.values()}
    for _, review, class_name in _reviewed_candidates(candidates, reviews):
        counts[class_name][review.status] += 1
    return counts


def inventory_counts(
    candidates: Iterable[AssetCandidate],
    reviews: Mapping[str, CandidateReview] | None = None,
    *,
    confirmed_only: bool = False,
) -> dict[str, int]:
    """Return confirmed counts, optionally including pending candidates."""
    counts = inventory_status_counts(candidates, reviews)
    if confirmed_only:
        return {name: statuses["confirmed"] for name, statuses in counts.items()}
    return {
        name: statuses["confirmed"] + statuses["pending"]
        for name, statuses in counts.items()
    }


def inventory_csv(
    candidates: Iterable[AssetCandidate],
    reviews: Mapping[str, CandidateReview] | None = None,
    *,
    confirmed_only: bool = False,
) -> str:
    """Write candidate rows or confirmed assets, using paths relative to the survey."""
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    candidates = list(candidates)
    include_sources = any(c.source_track_ids for c in candidates)
    writer.writerow(INVENTORY_COLUMNS + PLACEMENT_COLUMNS + (("source_track_ids",) if include_sources else ()))
    for candidate, review, class_name in _reviewed_candidates(candidates, reviews):
        if confirmed_only and review.status != "confirmed":
            continue
        row = (
            candidate.candidate_id,
            class_name,
            candidate.class_name,
            review.status,
            review.reason,
            candidate.track_id,
            f"{candidate.first_seen_s:.3f}",
            f"{candidate.last_seen_s:.3f}",
            f"{candidate.best_time_s:.3f}",
            f"{candidate.confidence:.4f}",
            candidate.hits,
            PurePosixPath("evidence") / candidate.evidence_path.name,
            f"{candidate.placement.time_s:.3f}"
            if candidate.placement is not None and candidate.placement.time_s is not None else "",
            candidate.placement.road_side if candidate.placement is not None else "",
        )
        if include_sources:
            ids = candidate.source_track_ids or (candidate.track_id,)
            row += ("|".join(map(str, ids)),)
        writer.writerow(row)
    return buffer.getvalue()
