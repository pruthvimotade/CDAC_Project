"""Prepare and read a local OpenStreetMap vector basemap."""

import argparse
import json
import os
from collections.abc import Iterator, Sequence
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

from config.config import PROJECT_DIR
from src.gps import RoutePoint

DEFAULT_OSM_DB = PROJECT_DIR / "output_videos" / "map-data" / "basemap.sqlite3"
OSM_TAGS = (
    "w/highway", "w/building", "w/waterway", "n/place", "wr/natural=water,wood",
    "wr/landuse=forest,grass,meadow,recreation_ground", "wr/leisure=park,garden,pitch,playground",
    "nwr/amenity=hospital,university,college,school,place_of_worship",
)
HIGHWAY_RANK = {
    "motorway": 9, "trunk": 8, "primary": 7, "secondary": 6, "tertiary": 5,
    "unclassified": 4, "residential": 4, "living_street": 3, "service": 2,
}


def _positions(coordinates: list) -> Iterator[tuple[float, float]]:
    if coordinates and isinstance(coordinates[0], (float, int)):
        yield coordinates[0], coordinates[1]
    else:
        for item in coordinates:
            yield from _positions(item)


def _feature_style(tags: dict, geometry_type: str) -> tuple[str, str, int] | None:
    highway = tags.get("highway", "")
    if geometry_type in {"LineString", "MultiLineString"}:
        if highway in HIGHWAY_RANK or highway.endswith("_link"):
            highway = highway.removesuffix("_link")
            return "road", highway, HIGHWAY_RANK.get(highway, 4)
        if tags.get("waterway") in {"river", "stream", "canal"}:
            return "waterway", "", 4
    elif geometry_type in {"Polygon", "MultiPolygon"}:
        if tags.get("natural") == "water":
            return "water", "", 5
        if (tags.get("natural") == "wood" or tags.get("landuse") in {"forest", "grass", "meadow", "recreation_ground"}
                or tags.get("leisure") in {"park", "garden", "pitch", "playground"}):
            return "green", "", 4
        if "building" in tags:
            return "building", "", 1
        if tags.get("amenity") and (tags.get("name:en") or tags.get("name")):
            return "landmark", "", 4
    elif geometry_type == "Point" and (tags.get("name:en") or tags.get("name")):
        if tags.get("place"):
            return "locality", tags["place"], 7
        if tags.get("amenity"):
            return "landmark", tags["amenity"], 4
    return None


def _index_geometry(database: sqlite3.Connection, feature: dict) -> None:
    geometry = feature.get("geometry") or {}
    tags = feature.get("properties") or {}
    style = _feature_style(tags, geometry.get("type", ""))
    if style is None:
        return
    coordinates = list(_positions(geometry.get("coordinates", [])))
    if not coordinates:
        return
    longitudes, latitudes = zip(*coordinates)
    kind, subtype, priority = style
    name = tags.get("name:en") or tags.get("name") or tags.get("ref") or ""
    feature_id = database.execute(
        "INSERT INTO features (kind, subtype, name, priority, geometry) VALUES (?, ?, ?, ?, ?)",
        (kind, subtype, name, priority, json.dumps(geometry, separators=(",", ":"))),
    ).lastrowid
    database.execute("INSERT INTO spatial VALUES (?, ?, ?, ?, ?)",
                     (feature_id, min(longitudes), max(longitudes), min(latitudes), max(latitudes)))


def build_osm_index(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="osm-index-", dir=destination.parent) as stage:
        filtered = Path(stage) / "context.osm.pbf"
        database_path = Path(stage) / "basemap.sqlite3"
        subprocess.run(["osmium", "tags-filter", str(source), *OSM_TAGS, "-o", str(filtered)], check=True)
        with closing(sqlite3.connect(database_path)) as database:
            database.executescript("""
                CREATE TABLE features (id INTEGER PRIMARY KEY, kind TEXT, subtype TEXT, name TEXT, priority INTEGER, geometry TEXT);
                CREATE VIRTUAL TABLE spatial USING rtree(id, west, east, south, north);
            """)
            with subprocess.Popen(["osmium", "export", str(filtered), "-f", "geojsonseq"],
                                  stdout=subprocess.PIPE, text=True, encoding="utf-8") as export:
                for line in export.stdout:
                    if line.strip():
                        _index_geometry(database, json.loads(line.lstrip("\x1e")))
                if export.wait():
                    raise RuntimeError("Osmium could not export the map geometries.")
            database.commit()
        database_path.replace(destination)


def route_bounds(route: Sequence[RoutePoint]) -> tuple[float, float, float, float]:
    points = [point for point in route if not point.suspicious_jump] or list(route)
    latitudes = [point.latitude for point in points]
    longitudes = [point.longitude for point in points]
    south, north = min(latitudes), max(latitudes)
    west, east = min(longitudes), max(longitudes)
    lat_pad = max(0.008, (north - south) * 0.32)
    lon_pad = max(0.010, (east - west) * 0.32)
    return west - lon_pad, south - lat_pad, east + lon_pad, north + lat_pad


def read_osm_context(route: Sequence[RoutePoint]) -> dict:
    expanded = DEFAULT_OSM_DB.with_name("survey.sqlite3")
    default = expanded if expanded.is_file() else DEFAULT_OSM_DB
    path = Path(os.environ.get("DASHCAM_OSM_DB", str(default)))
    features = []
    west, south, east, north = route_bounds(route)
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
            rows = database.execute("""
                SELECT features.kind, features.subtype, features.name, features.priority, features.geometry
                FROM spatial JOIN features USING (id)
                WHERE spatial.west <= ? AND spatial.east >= ? AND spatial.south <= ? AND spatial.north >= ?
                ORDER BY features.priority DESC LIMIT 6500
            """, (east, west, north, south))
            features = [
                {"type": "Feature", "geometry": json.loads(geometry),
                 "properties": {"kind": kind, "subtype": subtype, "name": name, "priority": priority}}
                for kind, subtype, name, priority, geometry in rows
            ]
    return {"type": "FeatureCollection", "features": features, "bbox": [west, south, east, north]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("osm_pbf", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OSM_DB)
    args = parser.parse_args()
    build_osm_index(args.osm_pbf, args.output)


if __name__ == "__main__":
    main()
