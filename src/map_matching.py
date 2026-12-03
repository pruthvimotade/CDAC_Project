"""Match the timed GPS trace against a locally hosted OSRM road network."""

import json
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

from src.gps import RoutePoint, haversine_m

DEFAULT_OSRM_URL = "http://127.0.0.1:5005"
MAX_MATCH_POINTS = 90
MAX_MATCH_GAP_S = 45
MIN_MATCH_CONFIDENCE = 0.25

Coordinate = tuple[float, float]


@dataclass(frozen=True)
class MatchedLeg:
    start_s: float
    end_s: float
    coordinates: tuple[Coordinate, ...]
    distance_m: float
    confidence: float


@dataclass(frozen=True)
class MatchedFix:
    time_s: float
    raw: Coordinate
    matched: Coordinate
    confidence: float


@dataclass(frozen=True)
class RoadMatch:
    legs: tuple[MatchedLeg, ...] = ()
    fixes: tuple[MatchedFix, ...] = ()
    status: str = "Unmatched"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def _local_osrm_url() -> str:
    base = os.environ.get("DASHCAM_OSRM_URL", DEFAULT_OSRM_URL).rstrip("/")
    url = urlsplit(base)
    if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username or url.password or url.query or url.fragment or url.path):
        raise ValueError("OSRM must be configured as a local HTTP service.")
    return base


def _trace_batches(points: Sequence[RoutePoint]) -> Iterable[list[RoutePoint]]:
    batch: list[RoutePoint] = []
    for point in points:
        if (point.suspicious_jump or (batch and point.elapsed_seconds - batch[-1].elapsed_seconds > MAX_MATCH_GAP_S)):
            if len(batch) >= 2:
                yield batch
            batch = []
        if point.suspicious_jump:
            continue
        if batch and int(point.elapsed_seconds) <= int(batch[-1].elapsed_seconds):
            continue
        batch.append(point)
        if len(batch) == MAX_MATCH_POINTS:
            yield batch
            batch = batch[-1:]
    if len(batch) >= 2:
        yield batch


def _coordinates(steps: Sequence[dict]) -> tuple[Coordinate, ...]:
    path: list[Coordinate] = []
    for step in steps:
        for point in step.get("geometry", {}).get("coordinates", []):
            longitude, latitude = point[:2]
            if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
                return ()
            coordinate = (longitude, latitude)
            if not path or coordinate != path[-1]:
                path.append(coordinate)
    return tuple(path)


def decode_match(points: Sequence[RoutePoint], response: dict) -> tuple[list[MatchedLeg], list[MatchedFix]]:
    """Use OSRM leg geometry between consecutive matched video observations."""
    matchings = response.get("matchings", [])
    tracepoints = response.get("tracepoints", [])
    if response.get("code") != "Ok" or len(tracepoints) != len(points):
        return [], []

    fixes: list[MatchedFix] = []
    legs: list[MatchedLeg] = []
    for index, (point, snap) in enumerate(zip(points, tracepoints)):
        if snap is None:
            continue
        matching = matchings[snap["matchings_index"]]
        confidence = float(matching["confidence"])
        if not math.isfinite(confidence) or confidence < MIN_MATCH_CONFIDENCE:
            continue
        matched = tuple(snap["location"][:2])
        fixes.append(MatchedFix(point.elapsed_seconds, (point.longitude, point.latitude), matched, confidence))
        following = tracepoints[index + 1] if index + 1 < len(points) else None
        waypoint = snap["waypoint_index"]
        if (following is None or following["matchings_index"] != snap["matchings_index"]
                or following["waypoint_index"] != waypoint + 1):
            continue
        leg = matching["legs"][waypoint]
        path = _coordinates(leg.get("steps", []))
        if path:
            # A zero-length match is a stationary interval rather than a connecting line.
            distance = float(leg["distance"])
            if math.isfinite(distance) and distance >= 0:
                legs.append(MatchedLeg(point.elapsed_seconds, points[index + 1].elapsed_seconds,
                                       path, distance, confidence))
    return legs, fixes


def match_route(points: Sequence[RoutePoint]) -> RoadMatch:
    if len(points) < 2:
        return RoadMatch(status="Insufficient GPS")
    try:
        base = _local_osrm_url()
    except ValueError:
        return RoadMatch(status="Local OSRM configuration needed")
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    legs: list[MatchedLeg] = []
    fixes: dict[float, MatchedFix] = {}
    unavailable = False
    for batch in _trace_batches(points):
        coordinates = ";".join(f"{point.longitude:.7f},{point.latitude:.7f}" for point in batch)
        query = urlencode({
            "steps": "true", "geometries": "geojson", "overview": "false", "gaps": "split", "tidy": "false",
            "timestamps": ";".join(str(int(point.elapsed_seconds)) for point in batch),
            "radiuses": ";".join(["22"] * len(batch)),
        })
        try:
            with opener.open(f"{base}/match/v1/driving/{coordinates}?{query}", timeout=12) as response:
                result = json.load(response)
            matched_legs, matched_fixes = decode_match(batch, result)
        except HTTPError as error:
            if error.code >= 500:
                unavailable = True
                break
            continue
        except (URLError, OSError, TimeoutError, KeyError, IndexError, ValueError, TypeError):
            unavailable = True
            break
        legs.extend(matched_legs)
        fixes.update((fix.time_s, fix) for fix in matched_fixes)
    if not legs:
        status = "Local OSRM unavailable" if unavailable else "Unmatched"
    else:
        status = "Matched" if len(legs) == len(points) - 1 else "Partial match"
    return RoadMatch(tuple(legs), tuple(fixes.values()), status)


def cumulative_distances(coordinates: Sequence[Coordinate]) -> list[float]:
    if not coordinates:
        return []
    distances = [0.0]
    for first, second in zip(coordinates, coordinates[1:]):
        distances.append(distances[-1] + haversine_m(first[::-1], second[::-1]))
    return distances
