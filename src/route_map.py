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

import pydeck as pdk
from pydeck.data_utils import compute_view
from pydeck.types import String

from config.config import PROJECT_DIR
from src.gps import RoutePoint, haversine_m
from src.observations import AssetObservation
from src.place_names import PlaceName, nearby_place

_ROUTE_COLUMNS = {"source_video", "frame_number", "elapsed_seconds", "latitude", "longitude", "speed_kmh"}
_ROUTE_COLOR = [67, 214, 232]
_FLAG_COLOR = [255, 166, 88]
_START_COLOR = [84, 235, 164]
_FINISH_COLOR = [255, 129, 150]
_PIN_COLORS = {
    "Light Pole": [199, 143, 235], "Speed Breaker": [235, 181, 98], "Zebra Crossing": [103, 222, 218],
}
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


def _marker_ground_position(item: AssetObservation, offset_m: float) -> list[float]:
    longitude, latitude = item.route_coordinates
    if item.road_side == "unknown" or item.heading is None:
        return [longitude, latitude]
    east, north = item.heading
    degrees = offset_m / 111_320 * (1 if item.road_side == "right" else -1)
    longitude_scale = max(0.1, math.cos(math.radians(latitude)))
    return [longitude + degrees * north / longitude_scale, latitude - degrees * east]


def _asset_markers(
    observations: Sequence[AssetObservation], meters_per_pixel: float, places: Sequence[PlaceName], *, tilted: bool,
) -> list[dict]:
    cluster_distance = min(70, 16 * meters_per_pixel)
    side_distance = max(8, min(45, 24 * meters_per_pixel))
    pole_height = max(12, min(85, 32 * meters_per_pixel))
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
        place = nearby_place([lon, lat], places)
        location = f"Route estimate {lat:.4f}°, {lon:.4f}°"
        if place is not None:
            location += f" · near {place.name}"
        ground = _marker_ground_position(representative, side_distance)
        height = pole_height if representative.class_name == "Light Pole" else pole_height * 0.55
        markers.append({
            "anchor": [lon, lat],
            "ground": ground,
            "position": [*ground, height] if tilted else ground,
            "label": f"{representative.class_name}" + (f" × {count}" if count > 1 else ""),
            "details": f"{side} · {timing}\n{location}\n{method}\n" + ", ".join(
                item.candidate.candidate_id for item in items
            ),
            "icon": _asset_icon(representative.class_name),
            "color": _PIN_COLORS[representative.class_name],
            "count_label": str(count) if count > 1 else "",
            "track_count": count,
        })
    return markers


def _place_labels(places: Sequence[PlaceName], positions: list[list[float]], view: pdk.ViewState) -> list[dict]:
    degrees_per_pixel = 360 / (512 * 2 ** view.zoom)
    latitude_scale = max(0.1, math.cos(math.radians(view.latitude)))

    def project(longitude: float, latitude: float) -> tuple[float, float]:
        return ((longitude - view.longitude) / degrees_per_pixel,
                (latitude - view.latitude) / (degrees_per_pixel * latitude_scale))

    stride = max(1, len(positions) // 48)
    route_pixels = [project(*position) for position in positions[::stride]]
    visible = []
    for place in places:
        x, y = project(place.longitude, place.latitude)
        if abs(x) <= 435 and abs(y) <= 240:
            distance = min(math.hypot(x - px, y - py) for px, py in route_pixels)
            visible.append((distance - 8 * place.priority, y, x, place))

    labels = []
    occupied: list[tuple[float, float]] = []
    names = set()
    for _, y, x, place in sorted(visible, key=lambda value: value[:3]):
        if place.name.casefold() in names or any(abs(x - px) < 120 and abs(y - py) < 28 for px, py in occupied):
            continue
        names.add(place.name.casefold())
        occupied.append((x, y))
        labels.append({
            "position": [place.longitude, place.latitude], "label": place.name,
            "details": f"Named locality · {place.latitude:.4f}°, {place.longitude:.4f}°",
        })
        if len(labels) == 7:
            break
    return labels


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


def make_route_deck(
    route: list[RoutePoint], observations: Sequence[AssetObservation] = (), *,
    places: Sequence[PlaceName] = (), tilted: bool = False,
    matched_paths: Sequence[Sequence[tuple[float, float]]] = (),
) -> pdk.Deck:
    positions = [[point.longitude, point.latitude] for point in route]
    view = compute_view(positions)
    view.zoom = max(0, min(view.zoom - 0.4, 18)) if len(route) > 1 else min(view.zoom, 16)
    meters_per_pixel = 78_272 * math.cos(math.radians(view.latitude)) / 2 ** view.zoom
    if tilted:
        view.pitch = 47
        view.bearing = -15
        view.zoom = min(18, view.zoom + 0.4)
    labels = _place_labels(places, positions, view)
    segments = [
        {"path": [start, finish], "color": _FLAG_COLOR if point.suspicious_jump else _ROUTE_COLOR}
        for start, finish, point in zip(positions, positions[1:], route[1:])
    ]
    if matched_paths:
        segments = [{"path": path, "color": _ROUTE_COLOR} for path in matched_paths if len(path) >= 2]
    trusted_paths = [(start, finish) for segment in segments if segment["color"] == _ROUTE_COLOR
                     for start, finish in zip(segment["path"], segment["path"][1:]) if start != finish]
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
        place = nearby_place(position, places) if not point.suspicious_jump else None
        locality = f"Near {place.name}\n" if place is not None else ""
        points.append({
            "position": position,
            "label": label,
            "color": color,
            "radius": radius,
            "details": (
                f"{locality}Video time: {point.elapsed_seconds:.2f} s\n"
                f"Coordinates: {point.latitude:.4f}°, {point.longitude:.4f}°\n"
                f"Displayed speed: {speed}\n"
                + ("Flagged incoming segment" if point.suspicious_jump else "Camera GPS observation")
            ),
            "label_offset": [0, 25] if label == "Finish" else [0, -25],
            "endpoint": f"{label} · near {place.name}" if place is not None and not labels else label,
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
                  get_position="position", get_text="endpoint", get_size=13, get_color=[237, 245, 246],
                  get_pixel_offset="label_offset", get_text_anchor=String("middle"),
                  get_alignment_baseline=String("center"), font_weight=700,
                  character_set=String("auto"),
                  background=True, get_background_color=[12, 22, 30, 230], background_padding=[5, 3]),
    ]
    if labels:
        layers.insert(1, pdk.Layer("TextLayer", id="gps-place-labels", data=labels, get_position="position",
                                  get_text="label", get_size=12, size_min_pixels=11, get_color=[173, 200, 208],
                                  get_pixel_offset=[0, -6], character_set=String("auto"),
                                  get_text_anchor=String("middle"), get_alignment_baseline=String("bottom"),
                                  background=True, get_background_color=[17, 32, 42, 215],
                                  background_padding=[4, 2], pickable=True))
    markers = _asset_markers(observations, meters_per_pixel, places, tilted=tilted)
    if markers:
        offsets = [marker for marker in markers if marker["ground"] != marker["anchor"]]
        if offsets:
            layers.insert(-1, pdk.Layer(
                "LineLayer", id="gps-roadside-offsets", data=offsets,
                get_source_position="anchor", get_target_position="ground",
                get_color=[114, 151, 164, 130], get_width=1,
            ))
        if tilted:
            layers.insert(-1, pdk.Layer(
                "LineLayer", id="gps-raised-pins", data=markers,
                get_source_position="ground", get_target_position="position", get_color="color", get_width=2,
            ))
        layers.insert(-1, pdk.Layer(
            "IconLayer", id="gps-asset-observations", data=markers, get_position="position", get_icon="icon",
            get_size=22, pickable=True,
        ))
        layers.insert(-1, pdk.Layer(
            "TextLayer", id="gps-asset-counts", data=[marker for marker in markers if marker["count_label"]],
            get_position="position", get_pixel_offset=[9, -9], get_text="count_label",
            get_size=9, font_weight=700, get_color=[236, 245, 247], background=True,
            get_background_color=[12, 22, 30, 240], background_padding=[2, 1],
            get_text_anchor=String("middle"), get_alignment_baseline=String("center"),
        ))
    return pdk.Deck(
        layers=layers, initial_view_state=view,
        views=[pdk.View(type="MapView", controller={"dragRotate": tilted, "touchRotate": tilted})],
        # Streamlit supplies an online default for an empty style. Use a self-contained style instead.
        map_provider=None, map_style="data:application/json;base64," + b64encode(
            json.dumps(_LOCAL_MAP_STYLE).encode("utf-8")
        ).decode("ascii"),
        tooltip={"text": "{label}\n{details}"},
    )
