"""Look up nearby Indian place names from the bundled offline gazetteer."""

import gzip
import math
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from config.config import PROJECT_DIR
from src.gps import RoutePoint, haversine_m

PLACE_NAMES_PATH = PROJECT_DIR / "assets" / "india-place-names.sqlite3.gz"


@dataclass(frozen=True)
class PlaceName:
    name: str
    latitude: float
    longitude: float
    priority: int = 0


@lru_cache(maxsize=1)
def _database_bytes(path: Path) -> bytes:
    with gzip.open(path, "rb") as file:
        return file.read()


def places_near_route(route: Sequence[RoutePoint], path: Path = PLACE_NAMES_PATH) -> list[PlaceName]:
    trusted = [point for point in route if not point.suspicious_jump]
    if not trusted or not path.is_file():
        return []
    latitudes = [point.latitude for point in trusted]
    longitudes = [point.longitude for point in trusted]
    middle_latitude = (min(latitudes) + max(latitudes)) / 2
    latitude_pad = 0.04
    longitude_pad = latitude_pad / max(0.1, math.cos(math.radians(middle_latitude)))
    bounds = (min(latitudes) - latitude_pad, max(latitudes) + latitude_pad,
              min(longitudes) - longitude_pad, max(longitudes) + longitude_pad)
    with closing(sqlite3.connect(":memory:")) as database:
        database.deserialize(_database_bytes(path))
        rows = database.execute(
            "SELECT name, latitude, longitude, priority FROM places "
            "WHERE latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ?",
            bounds,
        )
        return [PlaceName(*row) for row in rows]


def nearby_place(
    position: Sequence[float], places: Sequence[PlaceName], *, max_distance: float = 3000,
) -> PlaceName | None:
    """Use the closest named reference point, within a bounded distance."""
    longitude, latitude = position[:2]
    closest, distance_limit = None, max_distance
    for place in places:
        if abs(place.latitude - latitude) > distance_limit / 110_000:
            continue
        distance = haversine_m((latitude, longitude), (place.latitude, place.longitude))
        if distance < distance_limit:
            closest, distance_limit = place, distance
    return closest
