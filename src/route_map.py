"""Display the driven road and its estimated asset locations."""

from __future__ import annotations

import csv
import io
import json
import math
from base64 import b64encode
from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache
from html import escape

import pydeck as pdk
import streamlit as st
from pydeck.data_utils import compute_view
from pydeck.types import String

from config.config import PROJECT_DIR
from src.asset_placement import MAP_ASSET_CLASSES
from src.gps import RoutePoint, haversine_m
from src.observations import AssetObservation

_ROUTE_COLUMNS = {"source_video", "frame_number", "elapsed_seconds", "latitude", "longitude", "speed_kmh"}
_ROUTE_COLOR = [67, 214, 232]
_FLAG_COLOR = [255, 166, 88]
_START_COLOR = [84, 235, 164]
_FINISH_COLOR = [255, 129, 150]
_LOCAL_MAP_STYLE = {
    "version": 8,
    "sources": {},
    "layers": [{"id": "background", "type": "background", "paint": {"background-color": "#101e29"}}],
}


@lru_cache(maxsize=3)
def _asset_icon(class_name: str) -> dict:
    name = class_name.lower().replace(" ", "-")
    png = (PROJECT_DIR / "assets" / f"map-{name}.png").read_bytes()
    return {"url": "data:image/png;base64," + b64encode(png).decode("ascii"), "width": 96, "height": 96}


def read_route_csv(contents: str) -> list[RoutePoint]:
    """Validate a Phase 1 route CSV and recalculate segment lengths from its coordinates."""
    reader = csv.DictReader(io.StringIO(contents, newline=""))
    missing = _ROUTE_COLUMNS.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"Missing route columns: {', '.join(sorted(missing))}.")

    route: list[RoutePoint] = []
    for row in reader:
        try:
            source = row["source_video"].strip()
            frame = int(row["frame_number"])
            elapsed = float(row["elapsed_seconds"])
            lat, lon = float(row["latitude"]), float(row["longitude"])
            speed_text = row["speed_kmh"].strip()
            speed = float(speed_text) if speed_text else None
            jump_flag = (row.get("suspicious_jump") or "").strip().lower()
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(f"Route CSV line {reader.line_num} has a missing or malformed value.") from error

        if (not source or frame < 0 or not math.isfinite(elapsed) or elapsed < 0
                or not (-90 <= lat <= 90 and -180 <= lon <= 180)
                or (speed is not None and (not math.isfinite(speed) or speed < 0))
                or jump_flag not in {"", "false", "true"}):
            raise ValueError(f"Route CSV line {reader.line_num} has a value outside its valid range.")

        distance = interval = implied_speed = None
        if route:
            previous = route[-1]
            if source != previous.source_video:
                raise ValueError("A route CSV must contain positions from one source video.")
            if frame <= previous.frame_number or elapsed < previous.elapsed_seconds:
                raise ValueError("Route positions must follow source frame and time order.")
            distance = haversine_m((previous.latitude, previous.longitude), (lat, lon))
            interval = elapsed - previous.elapsed_seconds
            implied_speed = 3.6 * distance / interval if interval > 0 else None

        route.append(RoutePoint(
            source, frame, elapsed, lat, lon, speed, distance, interval, implied_speed,
            jump_flag == "true", row.get("jump_reason") or "",
        ))
    if not route:
        raise ValueError("The route CSV has no retained GPS positions.")
    return route


def _direction_arrow(start: list[float], finish: list[float], length: float) -> list[list[float]]:
    # Scale north/south to the Web Mercator view before constructing the wings.
    latitude_scale = max(0.1, math.cos(math.radians((start[1] + finish[1]) / 2)))
    dx, dy = finish[0] - start[0], (finish[1] - start[1]) / latitude_scale
    span = math.hypot(dx, dy)
    unit_x, unit_y = dx / span, dy / span
    tip_x, tip_y = start[0] + 0.76 * dx, start[1] + 0.76 * dy * latitude_scale
    width = length * 0.52
    return [
        [tip_x - length * unit_x - width * unit_y, tip_y + (-length * unit_y + width * unit_x) * latitude_scale],
        [tip_x, tip_y],
        [tip_x - length * unit_x + width * unit_y, tip_y + (-length * unit_y - width * unit_x) * latitude_scale],
    ]


def _marker_offset(item: AssetObservation) -> list[float]:
    if item.road_side == "unknown" or item.heading is None:
        return [0, 0]
    east, north = item.heading
    side = 24 if item.road_side == "right" else -24
    return [side * north, side * east]


def _asset_markers(observations: Sequence[AssetObservation], cluster_distance: float) -> list[dict]:
    nearby: dict[tuple[str, str], list[list[AssetObservation]]] = defaultdict(list)
    for item in sorted(observations, key=lambda observation: observation.time_s):
        if item.route_coordinates is None:
            continue
        groups = nearby[item.class_name, item.road_side]
        previous = groups[-1][0] if groups else None
        if (previous is not None and item.time_s - previous.time_s <= 12
                and haversine_m(previous.route_coordinates[::-1], item.route_coordinates[::-1]) <= cluster_distance):
            groups[-1].append(item)
        else:
            groups.append([item])

    markers = []
    for items in (items for groups in nearby.values() for items in groups):
        representative = items[len(items) // 2]
        lon, lat = representative.route_coordinates
        first, last = items[0].time_s, items[-1].time_s
        timing = f"{first:.2f} s" if first == last else f"{first:.2f}–{last:.2f} s"
        if representative.class_name == "Light Pole":
            side = (f"{representative.road_side.title()} of travel" if representative.road_side != "unknown"
                    else "Road side unclear")
        else:
            side = "On the surveyed route"
        method = ("Estimated from closest tracked frames" if all(item.has_encounter for item in items)
                  else "Includes approximate sightings from evidence frames")
        count = len(items)
        offset = _marker_offset(representative)
        markers.append({
            "position": [lon, lat],
            "label": f"{representative.class_name}" + (f" × {count}" if count > 1 else ""),
            "details": f"{side} · {timing}\n{method}\n" + ", ".join(item.candidate.candidate_id for item in items),
            "icon": _asset_icon(representative.class_name),
            "offset": offset,
            "count_offset": [offset[0] + 9, offset[1] - 9],
            "count_label": str(count) if count > 1 else "",
            "track_count": count,
        })
    return markers


def _coordinate_grid(longitude: float, latitude: float, zoom: float) -> list[dict]:
    degrees_per_pixel = 360 / (512 * 2 ** zoom)
    target = 75 * degrees_per_pixel
    magnitude = 10 ** math.floor(math.log10(target))
    step = next(magnitude * factor for factor in (1, 2, 5, 10) if magnitude * factor >= target)
    lon_extent, lat_extent = 900 * degrees_per_pixel, 500 * degrees_per_pixel
    left, right = max(-180, longitude - lon_extent), min(180, longitude + lon_extent)
    bottom, top = max(-85, latitude - lat_extent), min(85, latitude + lat_extent)
    longitude_lines = range(math.ceil(left / step), math.floor(right / step) + 1)
    latitude_lines = range(math.ceil(bottom / step), math.floor(top / step) + 1)
    return [
        {"path": [[line * step, bottom], [line * step, top]]} for line in longitude_lines
    ] + [
        {"path": [[left, line * step], [right, line * step]]} for line in latitude_lines
    ]


def make_route_deck(route: list[RoutePoint], observations: Sequence[AssetObservation] = ()) -> pdk.Deck:
    positions = [[point.longitude, point.latitude] for point in route]
    view = compute_view(positions)
    view.zoom = max(0, min(view.zoom - 0.4, 18)) if len(route) > 1 else min(view.zoom, 16)
    segments = [
        {"path": [start, finish], "color": _FLAG_COLOR if point.suspicious_jump else _ROUTE_COLOR}
        for start, finish, point in zip(positions, positions[1:], route[1:])
    ]
    trusted_paths = [segment["path"] for segment in segments
                     if segment["color"] == _ROUTE_COLOR and segment["path"][0] != segment["path"][1]]
    arrow_step = max(1, math.ceil(len(trusted_paths) / 5))
    arrow_length = 9 * 360 / (512 * 2 ** view.zoom)
    arrows = [{"path": _direction_arrow(*path, arrow_length)} for path in trusted_paths[::arrow_step]]
    points = []
    for index, (position, point) in enumerate(zip(positions, route)):
        label = "GPS update"
        color, radius = (_FLAG_COLOR if point.suspicious_jump else _ROUTE_COLOR), 3
        if index == 0:
            label = "Start" if len(route) > 1 else "Recorded position"
            color, radius = _START_COLOR, 7
        elif index == len(route) - 1:
            label, color, radius = "Finish", _FINISH_COLOR, 7
        speed = f"{point.speed_kmh:g} km/h" if point.speed_kmh is not None else "Unavailable"
        points.append({
            "position": position,
            "label": label,
            "color": color,
            "radius": radius,
            "details": (
                f"Video time: {point.elapsed_seconds:.2f} s\n"
                f"Coordinates: {point.latitude:.4f}°, {point.longitude:.4f}°\n"
                f"Displayed speed: {speed}\n"
                + ("Flagged incoming segment" if point.suspicious_jump else "Camera GPS observation")
            ),
            "label_offset": [0, 25] if label == "Finish" else [0, -25],
        })

    layers = [
        pdk.Layer("PathLayer", id="gps-coordinate-grid", data=_coordinate_grid(view.longitude, view.latitude, view.zoom),
                  get_path="path", get_color=[67, 101, 117, 82], get_width=1, width_units=String("pixels")),
        pdk.Layer("PathLayer", id="gps-road-outline", data=segments, get_path="path", get_color=[44, 77, 89],
                  get_width=15, width_units=String("pixels"), cap_rounded=True, joint_rounded=True),
        pdk.Layer("PathLayer", id="gps-route-path", data=segments, get_path="path", get_color="color",
                  get_width=3, width_units=String("pixels"), cap_rounded=True),
        pdk.Layer("PathLayer", id="gps-travel-direction", data=arrows, get_path="path",
                  get_color=[239, 252, 255], get_width=2.4, width_units=String("pixels"), cap_rounded=True),
        pdk.Layer("ScatterplotLayer", id="gps-route-points", data=points, get_position="position",
                  get_fill_color="color", get_radius="radius", radius_units=String("pixels"), radius_max_pixels=10,
                  stroked=True, get_line_color=[10, 29, 40], line_width_min_pixels=1, pickable=True),
        pdk.Layer("TextLayer", id="gps-endpoint-labels", data=[point for point in points if point["label"] != "GPS update"],
                  get_position="position", get_text="label", get_size=13, get_color=[237, 245, 246],
                  get_pixel_offset="label_offset", get_text_anchor=String("middle"),
                  get_alignment_baseline=String("center"), font_weight=700,
                  background=True, get_background_color=[12, 22, 30, 230], background_padding=[5, 3]),
    ]
    meters_per_pixel = 78_272 * math.cos(math.radians(view.latitude)) / 2 ** view.zoom
    markers = _asset_markers(observations, min(70, 16 * meters_per_pixel))
    if markers:
        layers.insert(-1, pdk.Layer(
            "IconLayer", id="gps-asset-observations", data=markers, get_position="position", get_icon="icon",
            get_pixel_offset="offset", get_size=22, pickable=True,
        ))
        layers.insert(-1, pdk.Layer(
            "TextLayer", id="gps-asset-counts", data=[marker for marker in markers if marker["count_label"]],
            get_position="position", get_pixel_offset="count_offset", get_text="count_label",
            get_size=9, font_weight=700, get_color=[236, 245, 247], background=True,
            get_background_color=[12, 22, 30, 240], background_padding=[2, 1],
            get_text_anchor=String("middle"), get_alignment_baseline=String("center"),
        ))
    return pdk.Deck(
        layers=layers, initial_view_state=view,
        views=[pdk.View(type="MapView", controller={"dragRotate": False, "touchRotate": False})],
        # Streamlit supplies an online default for an empty style. Use a self-contained style instead.
        map_provider=None, map_style="data:application/json;base64," + b64encode(
            json.dumps(_LOCAL_MAP_STYLE).encode("utf-8")
        ).decode("ascii"),
        tooltip={"text": "{label}\n{details}"},
    )


def show_route_map(route: list[RoutePoint], observations: Sequence[AssetObservation], gps_source: str = "") -> None:
    st.subheader("Journey map")
    if not route:
        st.info("No usable GPS readings were found in this video. The annotated video and review are available above.")
        return

    with st.container(border=True):
        distance = sum(point.distance_from_previous_m or 0 for point in route)
        mapped = sum(item.route_coordinates is not None for item in observations)
        cols = st.columns(3)
        cols[0].metric("Route length", f"{distance / 1000:.3f} km", border=True)
        cols[1].metric("GPS positions", len(route), border=True)
        cols[2].metric("Tracks on map", f"{mapped} / {len(observations)}", border=True)
        legend = "".join(
            f'<li><img src="{_asset_icon(name)["url"]}" alt="" loading="lazy">{escape(name)}</li>'
            for name in MAP_ASSET_CLASSES
        )
        st.html(f'<ul aria-label="Map symbols" class="map-legend">{legend}</ul>')
        st.caption("Symbols show estimated locations along the route. Light pole sides follow the direction of travel. "
                   "A number groups nearby tracks.")
        if any(point.suspicious_jump for point in route):
            st.caption("Orange route segments indicate flagged GPS jumps.")
        st.pydeck_chart(
            make_route_deck(route, observations),
            height=490,
            alt="Driven route with direction arrows and estimated signs for light poles, speed breakers, and zebra crossings.",
        )
        st.caption(" · ".join(filter(None, (gps_source, "Local coordinate grid, north up"))))
        first, last = route[0], route[-1]
        left, right = st.columns(2)
        left.caption(f"**Start** · {first.latitude:.4f}°, {first.longitude:.4f}°")
        right.caption(f"**Finish** · {last.latitude:.4f}°, {last.longitude:.4f}°")
