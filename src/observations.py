"""Join reviewed road assets to the recorded GPS route by video time."""

from __future__ import annotations

import csv
import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from src.asset_placement import MAP_ASSET_CLASSES, AssetPlacement, RoadSide
from src.gps import GpsSample, RoutePoint
from src.inventory import INVENTORY_COLUMNS, AssetCandidate, CandidateReview

MAX_INTERPOLATION_SECONDS = 10
MAX_SAMPLE_DISTANCE_SECONDS = 1.5


@dataclass(frozen=True)
class AssetObservation:
    candidate: AssetCandidate
    class_name: str
    time_s: float
    route_coordinates: tuple[float, float] | None
    heading: tuple[float, float] | None
    road_side: RoadSide
    has_encounter: bool


def _heading(start: RoutePoint, finish: RoutePoint) -> tuple[float, float] | None:
    latitude = math.radians((start.latitude + finish.latitude) / 2)
    east = (finish.longitude - start.longitude) * math.cos(latitude)
    north = finish.latitude - start.latitude
    length = math.hypot(east, north)
    return (east / length, north / length) if length else None


class _RouteLookup:
    def __init__(self, route: Sequence[RoutePoint], samples: Sequence[GpsSample]):
        self.route = route
        self.route_times = [point.elapsed_seconds for point in route]
        self.samples = []
        for sample in samples:
            index = bisect_right(self.route_times, sample.elapsed_seconds) - 1
            if sample.status != "ok" or index < 0:
                continue
            point = route[index]
            if (not point.suspicious_jump and sample.source_video == point.source_video
                    and (sample.latitude, sample.longitude) == (point.latitude, point.longitude)):
                self.samples.append(sample)
        self.sample_times = [sample.elapsed_seconds for sample in self.samples]

    def _segment_heading(self, index: int) -> tuple[float, float] | None:
        if not 0 <= index < len(self.route) - 1:
            return None
        start, finish = self.route[index:index + 2]
        if start.suspicious_jump or finish.suspicious_jump:
            return None
        return _heading(start, finish)

    def at_time(
        self, time_s: float,
    ) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        if not math.isfinite(time_s) or time_s < 0:
            return None, None

        index = bisect_right(self.route_times, time_s) - 1
        heading = self._segment_heading(index)
        if heading:
            start, finish = self.route[index:index + 2]
            gap = finish.elapsed_seconds - start.elapsed_seconds
            if 0 < gap <= MAX_INTERPOLATION_SECONDS:
                fraction = (time_s - start.elapsed_seconds) / gap
                return (
                    start.longitude + (finish.longitude - start.longitude) * fraction,
                    start.latitude + (finish.latitude - start.latitude) * fraction,
                ), heading

        after = bisect_left(self.sample_times, time_s)
        nearby = self.samples[max(0, after - 1):after + 1]
        if not nearby:
            return None, None
        sample = min(nearby, key=lambda value: abs(value.elapsed_seconds - time_s))
        if abs(sample.elapsed_seconds - time_s) > MAX_SAMPLE_DISTANCE_SECONDS:
            return None, None
        index = bisect_right(self.route_times, sample.elapsed_seconds) - 1
        return (sample.longitude, sample.latitude), self._segment_heading(index) or self._segment_heading(index - 1)


def map_observations(
    candidates: Sequence[AssetCandidate],
    reviews: Mapping[str, CandidateReview],
    route: Sequence[RoutePoint],
    samples: Sequence[GpsSample],
) -> list[AssetObservation]:
    """Map eligible tracks near their encounter frame, falling back to their evidence time."""
    lookup = _RouteLookup(route, samples)
    observations = []
    for candidate in candidates:
        review = reviews.get(candidate.candidate_id)
        if review is not None and review.status == "excluded":
            continue
        class_name = (review.class_name if review is not None else None) or candidate.class_name
        if class_name not in MAP_ASSET_CLASSES:
            continue

        placement = candidate.placement if class_name == candidate.class_name else None
        encounter_time = placement.time_s if placement is not None else None
        time_s = encounter_time if encounter_time is not None else candidate.best_time_s
        coordinates, heading = lookup.at_time(time_s)
        observations.append(AssetObservation(
            candidate, class_name, time_s, coordinates, heading,
            placement.road_side if placement is not None else "unknown", encounter_time is not None,
        ))
    return observations


def _saved_placement(row: dict[str, str]) -> AssetPlacement | None:
    time_text = row.get("encounter_time_s")
    side = row.get("estimated_road_side") or "unknown"
    time_s = float(time_text) if time_text else None
    if ((time_s is not None and (not math.isfinite(time_s) or time_s < 0))
            or side not in {"left", "right", "unknown"}):
        raise ValueError("invalid saved asset placement")
    if time_s is None and side == "unknown":
        return None
    return AssetPlacement(time_s, side)


def read_saved_candidates(path: Path) -> list[AssetCandidate]:
    """Load a local detection export for the reference demo."""
    evidence_dir = (path.parent / "evidence").resolve()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(INVENTORY_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("Saved candidates are missing inventory columns.")
        candidates = []
        for row in reader:
            try:
                evidence = (evidence_dir / PurePosixPath(row["evidence_path"]).name).resolve()
                if evidence.parent != evidence_dir or evidence.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    raise ValueError("invalid evidence path")
                candidates.append(AssetCandidate(
                    row["candidate_id"], row["detected_class"], int(row["track_id"]),
                    float(row["first_seen_s"]), float(row["last_seen_s"]), float(row["best_time_s"]),
                    float(row["detection_confidence"]), int(row["tracked_frames"]), evidence,
                    _saved_placement(row),
                    tuple(map(int, row["source_track_ids"].split("|")))
                    if "|" in (row.get("source_track_ids") or "") else (),
                ))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid saved candidate at line {reader.line_num}.") from error
    return candidates
