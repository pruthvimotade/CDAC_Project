"""Render the geographic survey, its road match and asset playback."""

import json
import os
import sqlite3
from base64 import b64encode
from collections.abc import Sequence
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import streamlit as st

from config.config import PROJECT_DIR
from src.asset_placement import MAP_ASSET_CLASSES
from src.gps import GpsSample, RoutePoint
from src.inventory import CandidateReview
from src.map_matching import RoadMatch, cumulative_distances, match_route
from src.observations import AssetObservation
from src.osm_basemap import read_osm_context
from src.place_names import nearby_place, places_near_route
from src.route_map import make_route_deck

_CLIENT = PROJECT_DIR / "assets" / "journey"
_COLORS = {"Light Pole": "#b66904", "Speed Breaker": "#b23b42", "Zebra Crossing": "#38485c"}


def _point_feature(coordinates, properties):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": coordinates}, "properties": properties}


def _line_feature(coordinates, properties):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coordinates}, "properties": properties}


def _features(features):
    return {"type": "FeatureCollection", "features": features}


def _raw_route(route: Sequence[RoutePoint]) -> dict:
    features = []
    for first, second in zip(route, route[1:]):
        # Keep suspect fixes as points. A dashed raw line never bridges a GPS gap.
        if first.suspicious_jump or second.suspicious_jump or second.elapsed_seconds - first.elapsed_seconds > 45:
            continue
        features.append(_line_feature([(first.longitude, first.latitude), (second.longitude, second.latitude)], {}))
    features.extend(_point_feature((point.longitude, point.latitude), {
        "time": point.elapsed_seconds, "speed": point.speed_kmh, "flagged": point.suspicious_jump,
    }) for point in route)
    return _features(features)


def _matched_route(match: RoadMatch) -> dict:
    return _features([
        _line_feature(leg.coordinates, {
            "start": leg.start_s, "end": leg.end_s, "confidence": leg.confidence, "distance": leg.distance_m,
            "cumulative": cumulative_distances(leg.coordinates),
        }) for leg in match.legs if len(leg.coordinates) >= 2
    ])


@lru_cache(maxsize=512)
def _thumbnail(path: Path, modified_ns: int) -> str:
    frame = cv2.imread(str(path))
    if frame is None:
        return ""
    height, width = frame.shape[:2]
    if width > 320:
        frame = cv2.resize(frame, (320, max(1, round(height * 320 / width))), interpolation=cv2.INTER_AREA)
    ok, image = cv2.imencode(".jpg", frame, (cv2.IMWRITE_JPEG_QUALITY, 78))
    return "data:image/jpeg;base64," + b64encode(image).decode("ascii") if ok else ""


def _asset_features(observations: Sequence[AssetObservation], *, evidence: bool) -> dict:
    features = []
    for observation in observations:
        if observation.route_coordinates is None:
            continue
        candidate = observation.candidate
        properties = {
            "id": candidate.candidate_id, "category": observation.class_name, "time": observation.time_s,
            "evidenceTime": candidate.best_time_s, "confidence": candidate.confidence, "side": observation.road_side,
            "heading": observation.heading,
            "method": "Approximate camera GPS at asset encounter" if observation.has_encounter
                      else "Approximate camera GPS at evidence frame",
        }
        if evidence and candidate.evidence_path.is_file():
            properties["evidence"] = _thumbnail(candidate.evidence_path, candidate.evidence_path.stat().st_mtime_ns)
        features.append(_point_feature(observation.route_coordinates, properties))
    return _features(features)


def _satellite_template() -> str:
    template = os.environ.get("DASHCAM_SATELLITE_TILES", "")
    parts = urlsplit(template)
    if (parts.scheme == "http" and parts.hostname in {"127.0.0.1", "localhost"}
            and not parts.username and all(token in template for token in ("{z}", "{x}", "{y}"))):
        return template
    return ""


@st.cache_data(ttl=90, max_entries=12, show_spinner=False)
def _road_match(route: tuple[RoutePoint, ...]) -> RoadMatch:
    return match_route(route)


@st.cache_data(ttl=60, max_entries=12, show_spinner=False)
def _map_context(route: tuple[RoutePoint, ...]) -> dict:
    try:
        return read_osm_context(route)
    except (OSError, ValueError, sqlite3.Error):
        return _features([])


@lru_cache(maxsize=1)
def _map_template() -> str:
    vendor = _CLIENT / "vendor"
    styles = "\n".join((vendor / file).read_text() for file in ("leaflet.css", "markercluster.css"))
    scripts = "\n".join((vendor / file).read_text() for file in ("leaflet.js", "leaflet.markercluster.js"))
    styles += "\n" + (_CLIENT / "map.css").read_text()
    scripts += "\n" + (_CLIENT / "map.js").read_text()
    template = (_CLIENT / "map.html").read_text()
    return template.replace("<!--STYLE-->", f"<style>{styles}</style>").replace("<!--SCRIPT-->", f"<script>{scripts}</script>")


def _endpoint(point: RoutePoint, places) -> dict:
    coordinates = (point.longitude, point.latitude)
    place = nearby_place(coordinates, places) if not point.suspicious_jump else None
    return {"coordinates": coordinates, "place": place.name if place else ""}


def _map_document(route, observations, match, context, places, samples, duration) -> str:
    snapshot = {
        "context": context, "matched": _matched_route(match), "raw": _raw_route(route),
        "assets": _asset_features(observations, evidence=True),
        "categories": [
            {"name": name, "color": _COLORS[name], "icon": "data:image/png;base64," + b64encode(
                (PROJECT_DIR / "assets" / f"map-{name.lower().replace(' ', '-')}.png").read_bytes()
            ).decode("ascii")} for name in MAP_ASSET_CLASSES
        ],
        "start": _endpoint(route[0], places), "finish": _endpoint(route[-1], places),
        "places": [{"name": place.name, "coordinates": [place.longitude, place.latitude]} for place in places],
        "duration": duration, "speeds": [[sample.elapsed_seconds, sample.speed_kmh] for sample in samples
                                        if sample.speed_kmh is not None],
        "satellite": _satellite_template(),
        "stationary": [[leg.start_s, leg.end_s, leg.coordinates[0]] for leg in match.legs if len(leg.coordinates) == 1],
    }
    data = json.dumps(snapshot, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    return _map_template().replace("<!--DATA-->", data)


def show_journey_map(
    route: list[RoutePoint], observations: Sequence[AssetObservation], reviews: dict[str, CandidateReview],
    samples: list[GpsSample], duration: float, gps_source: str, source_name: str,
) -> None:
    st.subheader("Journey map")
    if not route:
        st.info("No usable GPS readings were found in this video. The annotated video and review are available above.")
        return
    duration = max(duration, route[-1].elapsed_seconds, samples[-1].elapsed_seconds if samples else 0)
    match = _road_match(tuple(route))
    context = _map_context(tuple(route))
    places = places_near_route(route)
    confirmed = sum(reviews[observation.candidate.candidate_id].status == "confirmed"
                    for observation in observations if observation.candidate.candidate_id in reviews)
    plotted = sum(observation.route_coordinates is not None for observation in observations)
    distance = sum(leg.distance_m for leg in match.legs) if match.status == "Matched" else sum(
        point.distance_from_previous_m or 0 for point in route if not point.suspicious_jump
    )
    minutes, seconds = divmod(round(duration), 60)
    metrics = st.columns(4)
    metrics[0].metric("Survey distance", f"{distance / 1000:.2f} km", border=True,
                      help="Road-matched distance when the trace is fully matched. Otherwise the GPS estimate is shown.")
    metrics[1].metric("Confirmed assets", confirmed, border=True, help="Unique entries confirmed in the asset review.")
    metrics[2].metric("Video duration", f"{minutes:02d}:{seconds:02d}", border=True)
    metrics[3].metric("Map matching", match.status, border=True)
    st.caption(f"GPS positions {len(route)} · Plotted tracks {plotted} / {len(observations)}"
               + (f" · {gps_source}" if gps_source else ""))
    if match.legs:
        st.caption(f"{len(match.fixes)} GPS positions matched · Confidence {min(leg.confidence for leg in match.legs):.0%}–"
                   f"{max(leg.confidence for leg in match.legs):.0%}")
    else:
        st.info("The raw GPS trace is available. Journey playback needs a road match from local OSRM.")
    if not context["features"]:
        st.caption("Nearby names are shown where available. Detailed street geometry requires a local OpenStreetMap extract for this area.")

    view = st.radio("Map view", ("Street map", "3D"), horizontal=True, key="survey-map-view")
    if view == "3D":
        st.pydeck_chart(make_route_deck(route, observations, places=places, tilted=True,
                                       matched_paths=[leg.coordinates for leg in match.legs]), height=530,
                        alt="3D GPS route with approximate assets and nearby place names")
        st.caption("Right-drag to rotate. Raised pin heights are for display.")
    else:
        st.iframe(_map_document(route, observations, match, context, places, samples, duration), height=796,
                  alt="Interactive street map, vehicle playback and asset details")

    export = _features(_raw_route(route)["features"] + _matched_route(match)["features"]
                       + _asset_features(observations, evidence=False)["features"])
    export["source_video"] = source_name
    export["map_match"] = {"status": match.status, "fixes": [asdict(fix) for fix in match.fixes]}
    export["gps_samples"] = [asdict(sample) for sample in samples]
    st.download_button("Download route and assets (GeoJSON)", json.dumps(export), "survey-map.geojson",
                       "application/geo+json", on_click="ignore")
