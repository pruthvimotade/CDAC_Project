"""Extract GPS positions and displayed speed from a dashcam video overlay."""

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2

from src.gps import (
    DEFAULT_MAX_JUMP_M,
    DEFAULT_MAX_TRAVEL_SPEED_KMH,
    GpsSample,
    RoutePoint,
    build_route,
    parse_sample,
    summarize_route,
)
from src.gps_ocr import read_overlay_text

# Overlay of the F7N Elite at 2560 × 1440, expressed relative to the frame.
DEFAULT_CROP = (42 / 2560, 1338 / 1440, 1020 / 2560, 1388 / 1440)


def crop_pixels(crop, width, height):
    left, top, right, bottom = crop
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Crop must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1.")
    x1, y1, x2, y2 = round(left * width), round(top * height), round(right * width), round(bottom * height)
    if x1 == x2 or y1 == y2:
        raise ValueError("The configured crop is empty at this video's resolution.")
    return x1, y1, x2, y2


def sample_video(video: Path, *, interval_s: float, crop=DEFAULT_CROP, read_text=None):
    """Read the first frame at or after each sampling time, starting at zero."""
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("Sample interval must be a positive number of seconds.")

    reader = read_overlay_text if read_text is None else read_text
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open video: {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The video does not report a usable frame rate.")
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        reported_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not all(math.isfinite(value) and value >= 1 for value in (width, height)):
            raise ValueError("The video does not report usable frame dimensions.")
        width, height = int(width), int(height)
        x1, y1, x2, y2 = crop_pixels(crop, width, height)

        samples = []
        next_sample = 0
        elapsed = 0.0
        first_ms = 0.0
        frames_grabbed = 0
        timestamp_fallback_frames = 0
        while capture.grab():
            frame_number = frames_grabbed
            frames_grabbed += 1
            position_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            if frame_number == 0:
                if math.isfinite(position_ms) and position_ms >= 0:
                    first_ms = position_ms
            else:
                source_time = (position_ms - first_ms) / 1000
                if math.isfinite(source_time) and source_time > elapsed:
                    elapsed = source_time
                else:
                    # Match the detector's frame-rate fallback when timestamps are unavailable.
                    elapsed += 1 / fps
                    timestamp_fallback_frames += 1
            if elapsed + 1e-6 < next_sample * interval_s:
                continue
            next_sample = math.floor((elapsed + 1e-6) / interval_s) + 1

            decoded, frame = capture.retrieve()
            timestamp = round(elapsed, 6)
            if not decoded:
                samples.append(GpsSample(
                    source_video=video.name, frame_number=frame_number, elapsed_seconds=timestamp,
                    latitude=None, longitude=None, speed_kmh=None, status="unreadable",
                    diagnostic="source frame could not be decoded", raw_text="",
                ))
                continue
            if frame.shape[:2] != (height, width):
                raise ValueError("The video changes frame dimensions during GPS sampling.")
            text = reader(frame[y1:y2, x1:x2])
            samples.append(parse_sample(video.name, frame_number, timestamp, text))

        if not frames_grabbed:
            raise ValueError("OpenCV could not read any frames from this video.")
        metadata = {
            "source_video": video.name,
            "frame_width_px": width,
            "frame_height_px": height,
            "fps": fps,
            "reported_frame_count": int(reported_count) if math.isfinite(reported_count) and reported_count > 0 else None,
            "frames_grabbed": frames_grabbed,
            "last_frame_elapsed_seconds": round(elapsed, 6),
            "timestamp_fallback_frames": timestamp_fallback_frames,
            "sampling_interval_s": interval_s,
            "crop_normalized_ltrb": list(crop),
            "crop_pixels_ltrb": [x1, y1, x2, y2],
        }
        return samples, metadata
    finally:
        capture.release()


def _write_csv(path, row_type, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[field.name for field in fields(row_type)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def extract_gps(
    video: Path,
    output_dir: Path,
    *,
    interval_s: float = 1.0,
    crop=DEFAULT_CROP,
    max_jump_m: float = DEFAULT_MAX_JUMP_M,
    max_travel_speed_kmh: float = DEFAULT_MAX_TRAVEL_SPEED_KMH,
) -> dict:
    """Write the diagnostic samples, route points and validation summary for one clip."""
    video, output_dir = Path(video), Path(output_dir)
    if not video.is_file():
        raise FileNotFoundError(f"Input video not found: {video}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output_dir}")

    with TemporaryDirectory(prefix=".gps-", dir=output_dir) as temporary:
        stage = Path(temporary)
        samples, metadata = sample_video(video, interval_s=interval_s, crop=crop)
        route = build_route(samples, max_jump_m=max_jump_m, max_travel_speed_kmh=max_travel_speed_kmh)
        summary = {
            **metadata,
            **summarize_route(samples, route),
            "jump_distance_threshold_m": max_jump_m,
            "jump_speed_threshold_kmh": max_travel_speed_kmh,
        }
        _write_csv(stage / "gps_samples.csv", GpsSample, samples)
        _write_csv(stage / "gps_route.csv", RoutePoint, route)
        (stage / "gps_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for filename in ("gps_samples.csv", "gps_route.csv", "gps_summary.json"):
            (stage / filename).rename(output_dir / filename)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="original dashcam video with an on-screen GPS overlay")
    parser.add_argument("--output-dir", type=Path, help="empty run directory (default: a new folder under output_videos)")
    parser.add_argument("--interval-s", type=float, default=1.0, help="seconds between samples (default: 1)")
    parser.add_argument(
        "--crop", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        default=DEFAULT_CROP, help="overlay rectangle in normalized frame coordinates (default: F7N Elite lower left)",
    )
    parser.add_argument(
        "--max-jump-m", type=float, default=DEFAULT_MAX_JUMP_M,
        help=f"flag a route segment beyond this distance (default: {DEFAULT_MAX_JUMP_M:g} m)",
    )
    parser.add_argument(
        "--max-travel-speed-kmh", type=float, default=DEFAULT_MAX_TRAVEL_SPEED_KMH,
        help=f"flag a route segment beyond this implied speed (default: {DEFAULT_MAX_TRAVEL_SPEED_KMH:g} km/h)",
    )
    args = parser.parse_args()
    output_dir = args.output_dir or Path("output_videos") / f"{args.video.stem}-gps-{uuid4().hex[:8]}"
    if any(not math.isfinite(value) or value <= 0
           for value in (args.interval_s, args.max_jump_m, args.max_travel_speed_kmh)):
        parser.error("Sampling interval and jump thresholds must be positive, finite numbers.")

    try:
        summary = extract_gps(
            args.video, output_dir, interval_s=args.interval_s, crop=args.crop,
            max_jump_m=args.max_jump_m, max_travel_speed_kmh=args.max_travel_speed_kmh,
        )
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"Could not extract GPS: {error}", file=sys.stderr)
        return 1

    print(f"Samples: {summary['attempted_samples']} attempted, {summary['parsed_samples']} parsed, "
          f"{summary['invalid_samples']} invalid, {summary['unreadable_samples']} unreadable.")
    print(f"Route: {summary['retained_positions']} positions, {summary['route_length_m'] / 1000:.3f} km, "
          f"{summary['suspicious_jumps']} flagged jumps.")
    print(f"Route, samples and summary: {output_dir}")
    return int(summary["parsed_samples"] == 0)


if __name__ == "__main__":
    raise SystemExit(main())
