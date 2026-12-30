"""Parse dashcam overlay readings and build a route from sampled coordinates."""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import asin, cos, isfinite, radians, sin, sqrt
from statistics import median
from typing import Literal

GpsStatus = Literal["ok", "invalid", "unreadable"]

_COORDINATE = re.compile(
    r"(?<![A-Z])([NSEW])\s*[:=;]?\s*([+-]?\d+\s*[.,]\s*\d+)(?!\d|[.,]\s*\d)"
)
_SIGNED_DECIMAL = r"[+-]?\d+\s*[.,]\s*\d+"
_TRAILING_HEMISPHERE = re.compile(rf"(?<![\w.])({_SIGNED_DECIMAL})\s*°?\s*([NSEW])\b")
_AXIS_LABEL = re.compile(rf"\b(LAT(?:ITUDE)?|LON(?:G(?:ITUDE)?)?)\s*[:=]?\s*({_SIGNED_DECIMAL})")
_GPS_PAIR = re.compile(rf"\bGPS\s*[:=]\s*({_SIGNED_DECIMAL})\s*[,/]\s*({_SIGNED_DECIMAL})")
_SPEED_UNIT = r"K\s*M\s*(?:/\s*)?H|K\s*P\s*H"
_SPEED = re.compile(rf"(?<![\w.,+-])([+-]?\d+(?:\s*[.,]\s*\d+)?)\s*(?:{_SPEED_UNIT})\b")

EARTH_RADIUS_M = 6_371_000.0
DEFAULT_MAX_JUMP_M = 250.0
DEFAULT_MAX_TRAVEL_SPEED_KMH = 180.0


@dataclass(frozen=True)
class GpsSample:
    source_video: str
    frame_number: int
    elapsed_seconds: float
    latitude: float | None
    longitude: float | None
    speed_kmh: float | None
    status: GpsStatus
    diagnostic: str
    raw_text: str


@dataclass(frozen=True)
class RoutePoint:
    source_video: str
    frame_number: int
    elapsed_seconds: float
    latitude: float
    longitude: float
    speed_kmh: float | None
    distance_from_previous_m: float | None
    interval_from_previous_s: float | None
    implied_speed_kmh: float | None
    suspicious_jump: bool
    jump_reason: str


def _number(text: str) -> float:
    return float("".join(text.split()).replace(",", "."))


def _signed_reading(value: str, positive: str, negative: str) -> tuple[str, str]:
    return (negative if value.startswith("-") else positive), value


def _read_coordinates(text: str) -> list[tuple[str, str]]:
    prefix = _COORDINATE.findall(text)
    if {direction in "NS" for direction, _ in prefix} == {True, False}:
        return prefix

    labelled = [
        _signed_reading(value, "N", "S") if axis.startswith("LAT") else _signed_reading(value, "E", "W")
        for axis, value in _AXIS_LABEL.findall(text)
    ]
    if labelled:
        return labelled

    trailing = [(direction, value) for value, direction in _TRAILING_HEMISPHERE.findall(text)]
    if {direction in "NS" for direction, _ in trailing} == {True, False}:
        return trailing

    pair = _GPS_PAIR.search(text)
    if pair is not None:
        return [_signed_reading(pair[1], "N", "S"), _signed_reading(pair[2], "E", "W")]
    return prefix


def _coordinate(
    readings: list[tuple[str, str]], hemispheres: str, limit: float, axis: str
) -> float | None:
    values = set()
    for direction, text in readings:
        if direction not in hemispheres:
            continue
        value = _number(text)
        sign = 1 if direction == hemispheres[0] else -1
        if value and text.startswith(("-", "+")) and value * sign < 0:
            raise ValueError(f"{axis} sign conflicts with {direction}")
        if not -limit <= value <= limit:
            raise ValueError(f"{axis} outside valid range")
        values.add(sign * abs(value))
    if len(values) > 1:
        raise ValueError(f"conflicting {axis} readings")
    return next(iter(values), None)


def _read_speed(text: str) -> tuple[float | None, str]:
    readings = {_number(value) for value in _SPEED.findall(text)}
    if not readings:
        return None, "speed unreadable or missing"
    if len(readings) > 1:
        return None, "conflicting speed readings"
    speed = next(iter(readings))
    if not isfinite(speed) or speed < 0:
        return None, "invalid speed"
    return speed, ""


def parse_sample(
    source_video: str, frame_number: int, elapsed_seconds: float, raw_text: str
) -> GpsSample:
    """Parse a single overlay, keeping its raw text and coordinate status."""
    if frame_number < 0 or not isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError("Frame number and elapsed time must be nonnegative")

    text = unicodedata.normalize("NFKC", raw_text).upper().replace("−", "-")
    # Vision can read the F7N colon as º or x and its decimal as a gap or dash.
    # Only repair a paired, fixed-precision overlay next to its speed unit.
    text = re.sub(
        rf"({_SPEED_UNIT})\s+([NS])[:=;°OX]?\s*(\d{{1,2}})[., -](\d{{4}})\s+"
        r"([EW])[:=;°OX]?\s*(\d{1,3})[., -](\d{4})(?!\d)",
        r"\1 \2:\3.\4 \5:\6.\7", text,
    )
    readings = _read_coordinates(text)
    coordinates: dict[str, float | None] = {}
    diagnostics = []
    status: GpsStatus = "ok"
    for axis, hemispheres, limit in (("latitude", "NS", 90), ("longitude", "EW", 180)):
        try:
            value = _coordinate(readings, hemispheres, limit, axis)
        except ValueError as error:
            status = "invalid"
            coordinates[axis] = None
            diagnostics.append(str(error))
            continue
        coordinates[axis] = value
        if value is None:
            if status == "ok":
                status = "unreadable"
            diagnostics.append(f"{axis} unreadable or missing")
    speed, speed_diagnostic = _read_speed(text)
    if speed_diagnostic:
        diagnostics.append(speed_diagnostic)
    return GpsSample(
        source_video,
        frame_number,
        elapsed_seconds,
        coordinates["latitude"],
        coordinates["longitude"],
        speed,
        status,
        ". ".join(diagnostics),
        raw_text,
    )


def haversine_m(first: tuple[float, float], second: tuple[float, float]) -> float:
    """Return the great-circle distance between two decimal-degree pairs."""
    lat1, lon1 = map(radians, first)
    lat2, lon2 = map(radians, second)
    a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_M * asin(sqrt(min(a, 1.0)))


def build_route(
    samples: Iterable[GpsSample],
    *,
    max_jump_m: float = DEFAULT_MAX_JUMP_M,
    max_travel_speed_kmh: float = DEFAULT_MAX_TRAVEL_SPEED_KMH,
) -> list[RoutePoint]:
    """Keep the first reading of each coordinate run and flag suspicious segments."""
    if not all(isfinite(limit) and limit > 0 for limit in (max_jump_m, max_travel_speed_kmh)):
        raise ValueError("Jump thresholds must be finite and greater than zero")
    route: list[RoutePoint] = []
    previous_sample: GpsSample | None = None
    for sample in samples:
        if previous_sample is not None and (
            sample.source_video != previous_sample.source_video
            or sample.elapsed_seconds < previous_sample.elapsed_seconds
        ):
            raise ValueError("Route samples must be time-ordered and from one video")
        previous_sample = sample
        if sample.status != "ok" or sample.latitude is None or sample.longitude is None:
            continue

        distance = interval = implied_speed = None
        reasons = []
        if route:
            previous = route[-1]
            current_pair = (sample.latitude, sample.longitude)
            previous_pair = (previous.latitude, previous.longitude)
            if current_pair == previous_pair:
                continue
            distance = haversine_m(previous_pair, current_pair)
            interval = sample.elapsed_seconds - previous.elapsed_seconds
            if distance > max_jump_m:
                reasons.append(f"segment exceeds {max_jump_m:g} m")
            if interval <= 0:
                reasons.append("coordinate changed without elapsed video time")
            else:
                implied_speed = 3.6 * distance / interval
                if implied_speed > max_travel_speed_kmh:
                    reasons.append(f"implied speed exceeds {max_travel_speed_kmh:g} km/h")

        route.append(
            RoutePoint(
                sample.source_video,
                sample.frame_number,
                sample.elapsed_seconds,
                sample.latitude,
                sample.longitude,
                sample.speed_kmh,
                distance,
                interval,
                implied_speed,
                bool(reasons),
                ". ".join(reasons),
            )
        )
    return route


def _endpoint(point: RoutePoint) -> dict[str, float | int]:
    return {
        "latitude": point.latitude,
        "longitude": point.longitude,
        "elapsed_seconds": point.elapsed_seconds,
        "frame_number": point.frame_number,
    }


def summarize_route(samples: Sequence[GpsSample], route: Sequence[RoutePoint]) -> dict:
    """Summarize sample coverage and the observed polyline, including flagged segments."""
    counts = Counter(sample.status for sample in samples)
    distances = [point.distance_from_previous_m for point in route if point.distance_from_previous_m is not None]
    intervals = [point.interval_from_previous_s for point in route if point.interval_from_previous_s is not None]
    return {
        "attempted_samples": len(samples),
        "parsed_samples": counts["ok"],
        "invalid_samples": counts["invalid"],
        "unreadable_samples": counts["unreadable"],
        "samples_without_speed": sum(sample.speed_kmh is None for sample in samples),
        "retained_positions": len(route),
        "distinct_positions": len({(point.latitude, point.longitude) for point in route}),
        "start": _endpoint(route[0]) if route else None,
        "end": _endpoint(route[-1]) if route else None,
        "route_length_m": sum(distances),
        "median_update_interval_s": median(intervals) if intervals else None,
        "min_update_interval_s": min(intervals, default=None),
        "max_update_interval_s": max(intervals, default=None),
        "max_segment_m": max(distances, default=None),
        "suspicious_jumps": sum(point.suspicious_jump for point in route),
    }
