"""Find timed GPS in the video metadata or on the dashcam image."""

import json
import logging
import math
import platform
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from extract_gps import sample_video
from src.gps import GpsSample, build_route, parse_sample

_LOGGER = logging.getLogger(__name__)


def _embedded_readings(tags: dict, source_video: str, fps: float) -> list[GpsSample]:
    timed_records = defaultdict(dict)
    for title, value in tags.items():
        group, separator, field = title.rpartition(":")
        if separator:
            timed_records[group][field] = value

    samples = {}
    for record in timed_records.values():
        try:
            time_s = float(record["SampleTime"])
            lat, lon = float(record["GPSLatitude"]), float(record["GPSLongitude"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(time_s) or time_s < 0 or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        if (lat, lon) == (0, 0):
            continue
        text = f"GPS: {lat:.7f}, {lon:.7f}"
        samples[time_s] = parse_sample(source_video, round(time_s * fps), time_s, text)
    return [samples[time_s] for time_s in sorted(samples)]


def _read_embedded(video: Path) -> list[GpsSample]:
    executable = shutil.which("exiftool")
    if executable is None:
        return []
    probe = cv2.VideoCapture(str(video))
    try:
        fps = probe.get(cv2.CAP_PROP_FPS)
        frame_count = probe.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        probe.release()
    if not math.isfinite(fps) or fps <= 0:
        return []

    try:
        result = subprocess.run(
            [executable, "-ee", "-G3", "-n", "-j", "-SampleTime", "-GPSLatitude", "-GPSLongitude", str(video.resolve())],
            check=True, capture_output=True, timeout=25,
        )
        outputs = json.loads(result.stdout)
        if not outputs:
            return []
        samples = _embedded_readings(outputs[0], video.name, fps)
        return [sample for sample in samples if frame_count <= 0 or sample.frame_number <= frame_count + fps]
    except (OSError, subprocess.SubprocessError, ValueError):
        _LOGGER.debug("Could not read embedded GPS for this video", exc_info=True)
        return []


def _recognize_frames(folder: Path) -> dict[str, str]:
    clang = shutil.which("clang") if platform.system() == "Darwin" else None
    if clang is not None:
        reader = folder / "read_overlay"
        try:
            subprocess.run([clang, "-fobjc-arc", "-framework", "Foundation", "-framework", "Vision",
                            str(Path(__file__).with_name("read_overlay.m")), "-o", str(reader)],
                           capture_output=True, check=True, timeout=30)
            result = subprocess.run([str(reader), str(folder)], capture_output=True, check=True, timeout=180)
            recognized = json.loads(result.stdout)
            if recognized:
                return recognized
        except (OSError, subprocess.SubprocessError, ValueError):
            _LOGGER.debug("Apple Vision could not read the overlay", exc_info=True)

    tesseract = shutil.which("tesseract")
    if tesseract is None:
        return {}
    recognized = {}
    for frame in folder.glob("*.jpg"):
        try:
            result = subprocess.run([tesseract, str(frame), "stdout", "--psm", "11"],
                                    capture_output=True, text=True, check=True, timeout=8)
        except (OSError, subprocess.SubprocessError):
            _LOGGER.debug("Tesseract could not read the overlay", exc_info=True)
            break
        recognized[frame.stem] = result.stdout
    return recognized


def _read_other_overlay(video: Path, interval_s: float) -> list[GpsSample]:
    with TemporaryDirectory(prefix="dashcam-ocr-") as directory:
        folder = Path(directory)
        index = 0

        def save_frame(frame) -> str:
            nonlocal index
            index += 1
            height = frame.shape[0]
            # Preserving both strips at full width keeps small GPS text legible at any corner.
            strips = cv2.vconcat([frame[:max(1, height // 4)], frame[max(0, 3 * height // 4):]])
            name = str(index)
            return name if cv2.imwrite(str(folder / f"{name}.jpg"), strips) else ""

        samples, _ = sample_video(video, interval_s=interval_s, crop=(0, 0, 1, 1), read_text=save_frame)
        recognized = _recognize_frames(folder)
        return [parse_sample(sample.source_video, sample.frame_number, sample.elapsed_seconds,
                             recognized.get(sample.raw_text, "")) for sample in samples]


def _usable(samples: list[GpsSample]) -> bool:
    parsed = sum(sample.status == "ok" for sample in samples)
    if parsed == 0 or (len(samples) > 1 and parsed == 1):
        return False
    route = build_route(samples)
    return sum(point.suspicious_jump for point in route) <= (len(route) - 1) // 4


def read_video_gps(video: Path, *, interval_s: float = 1.0) -> tuple[list[GpsSample], str]:
    embedded = _read_embedded(video)
    if len(embedded) >= 2 and _usable(embedded):
        return embedded, "Embedded dashcam GPS"

    standard, _ = sample_video(video, interval_s=interval_s)
    if _usable(standard):
        return standard, "Dashcam overlay"

    alternate = _read_other_overlay(video, interval_s)
    if _usable(alternate):
        return alternate, "Dashcam overlay"
    return [], ""
