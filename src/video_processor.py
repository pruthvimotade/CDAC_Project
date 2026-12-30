"""Run dashcam inference and keep review evidence for each track."""

import math
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import cv2
import numpy as np

from config.config import (
    CLASS_NAMES,
    DEFAULT_CONFIDENCE,
    DEFAULT_INFERENCE_SIZE,
    GUARDRAIL_CLASS_ID,
    INFERENCE_SIZES,
)
from src.asset_placement import MAP_ASSET_CLASSES, PlacementEvidence
from src.detector import GuardrailVideoTracker, load_guardrail_model, load_model, validate_confidence
from src.continuity import PathEnds, Sample, candidate_groups
from src.inventory import AssetCandidate
from src.survey_filters import SurveySettings, filter_base


@dataclass
class VideoResult:
    annotated_path: Path
    candidates: list[AssetCandidate]
    frame_counts: dict[str, int]
    frames_processed: int
    fps: float
    image_size: int = DEFAULT_INFERENCE_SIZE
    settings: SurveySettings | None = None


@dataclass
class _Evidence:
    time_s: float
    confidence: float
    path: Path
    observations: int


@dataclass
class _Track:
    first_seen_s: float
    last_seen_s: float
    classes: dict[int, _Evidence] = field(default_factory=dict)
    placements: dict[int, PlacementEvidence] = field(default_factory=dict)
    paths: dict[int, PathEnds] = field(default_factory=dict)

    @property
    def label(self):
        return max(self.classes, key=lambda k: (self.classes[k].observations, self.classes[k].confidence))


def _write_evidence(
    frame: np.ndarray, xyxy: list[float], class_name: str, confidence: float, path: Path
) -> None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(round, xyxy)
    margin_x = max(60, (x2 - x1) // 2)
    margin_y = max(60, (y2 - y1) // 2)
    left, top = max(0, x1 - margin_x), max(0, y1 - margin_y)
    right, bottom = min(width, x2 + margin_x), min(height, y2 + margin_y)
    evidence = frame[top:bottom, left:right].copy()
    scale = min(1, 1280 / max(evidence.shape[:2]))
    if scale < 1:
        evidence = cv2.resize(evidence, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    start = (round((x1 - left) * scale), round((y1 - top) * scale))
    end = (round((x2 - left) * scale), round((y2 - top) * scale))
    color = (25, 210, 255)
    cv2.rectangle(evidence, start, end, color, 2)
    label_at = (max(0, start[0]), max(16, start[1] - 6))
    label = f"{class_name} {confidence:.0%}"
    cv2.putText(evidence, label, label_at, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(evidence, label, label_at, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    encoded, jpg = cv2.imencode(".jpg", evidence)
    if not encoded:
        raise RuntimeError("OpenCV could not encode the evidence image.")
    path.write_bytes(jpg.tobytes())


def _record_frame(result, frame, time_s, tracks, frame_counts, scratch_dir, track_id_offset=0):
    boxes = result.boxes
    if boxes is None or not len(boxes):
        return

    class_ids = boxes.cls.int().tolist()
    for class_id in class_ids:
        frame_counts[CLASS_NAMES[class_id]] += 1

    if boxes.id is None:
        return

    height, width = frame.shape[:2]
    for track_id, class_id, score, xyxy in zip(
        boxes.id.int().tolist(), class_ids, boxes.conf.tolist(), boxes.xyxy.tolist()
    ):
        track_id += track_id_offset
        track = tracks.setdefault(track_id, _Track(time_s, time_s))
        track.last_seen_s = time_s
        if class_id not in track.paths:
            track.paths[class_id] = PathEnds()
        track.paths[class_id].observe(Sample.from_box(time_s, xyxy, width, height))
        class_name = CLASS_NAMES[class_id]
        if class_name in MAP_ASSET_CLASSES:
            if class_id not in track.placements:
                track.placements[class_id] = PlacementEvidence()
            track.placements[class_id].observe(class_name, xyxy, time_s, width, height)
        previous = track.classes.get(class_id)
        if previous is not None and previous.confidence >= score:
            previous.observations += 1
            continue

        evidence = scratch_dir / f"{track_id}-{class_id}.jpg"
        _write_evidence(frame, xyxy, class_name, score, evidence)
        hits = 1 if previous is None else previous.observations + 1
        track.classes[class_id] = _Evidence(time_s, score, evidence, hits)


def _finalize_candidates(tracks: dict[int, _Track], evidence_dir: Path,
                         settings=SurveySettings()) -> list[AssetCandidate]:
    candidates = []
    for ids in candidate_groups(tracks, settings):
        track_id = ids[0]
        class_id = tracks[track_id].label
        pieces = [tracks[k].classes[class_id] for k in ids]
        evidence = max(pieces, key=lambda item: item.confidence)
        candidate_id = f"T{track_id:05d}"
        evidence_path = evidence_dir / f"{candidate_id}.jpg"
        evidence.path.rename(evidence_path)
        placement = PlacementEvidence()
        for key in ids:
            if class_id in tracks[key].placements:
                placement.combine(tracks[key].placements[class_id])
        candidates.append(
            AssetCandidate(
                candidate_id=candidate_id,
                class_name=CLASS_NAMES[class_id],
                track_id=track_id,
                first_seen_s=tracks[track_id].first_seen_s,
                last_seen_s=tracks[ids[-1]].last_seen_s,
                best_time_s=evidence.time_s,
                confidence=evidence.confidence,
                hits=sum(piece.observations for piece in pieces),
                evidence_path=evidence_path,
                placement=placement.estimate(),
                source_track_ids=tuple(ids) if len(ids) > 1 else (),
            )
        )
    return candidates


def _ffmpeg_path() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


@contextmanager
def _video_encoder(
    output: Path, width: int, height: int, fps: float
) -> Iterator[Callable[[np.ndarray], None]]:
    ffmpeg = _ffmpeg_path()
    if ffmpeg is None:
        # Some OpenCV builds provide H.264 through a system or bundled encoder.
        pad_x, pad_y = width % 2, height % 2
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"avc1"), fps, (width + pad_x, height + pad_y)
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError("H.264 encoding is unavailable. Install imageio-ffmpeg.")

        def write_padded(frame: np.ndarray) -> None:
            writer.write(cv2.copyMakeBorder(frame, 0, pad_y, 0, pad_x, cv2.BORDER_CONSTANT))

        try:
            yield write_padded if pad_x or pad_y else writer.write
        finally:
            writer.release()
        return

    command = [
        ffmpeg,
        "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-an",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]
    with TemporaryFile() as stderr:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=stderr) as encoder:
            def write_frame(frame: np.ndarray) -> None:
                encoder.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))

            write_error = None
            try:
                yield write_frame
            except BrokenPipeError as error:
                write_error = error
            except BaseException:
                encoder.kill()
                raise
            finally:
                try:
                    encoder.stdin.close()
                except BrokenPipeError as error:
                    write_error = error

            if encoder.wait() != 0 or write_error is not None:
                stderr.seek(0)
                detail = stderr.read().decode(errors="replace").strip()
                message = f"FFmpeg could not encode the annotated video. {detail}".strip()
                raise RuntimeError(message) from write_error


def _check_video_output(path: Path, description: str) -> None:
    # Some backends accept frames without reporting write failures.
    capture = cv2.VideoCapture(str(path))
    try:
        readable, _ = capture.read()
        if not readable:
            raise RuntimeError(f"The encoder did not produce a readable {description}.")
    finally:
        capture.release()


def make_video_preview(input_path: Path, output_path: Path) -> None:
    """Encode the first few seconds of a dashcam clip for browser playback."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError("Choose a new file for the video preview.")

    capture = cv2.VideoCapture()
    try:
        if not capture.open(str(input_path)):
            raise ValueError("OpenCV could not open this video for preview.")
        read, frame = capture.read()
        if not read:
            raise ValueError("OpenCV could not read any frames for the preview.")

        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = 25.0
        frame_limit = max(1, int(8 * source_fps))
        stride = max(1, math.ceil(source_fps / 15))
        source_height, source_width = frame.shape[:2]
        width = min(source_width, 960)
        height = max(1, round(source_height * width / source_width))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".preview-", dir=output_path.parent) as staging:
            staged_preview = Path(staging) / "preview.mp4"
            with _video_encoder(staged_preview, width, height, source_fps / stride) as write_frame:
                for source_index in range(frame_limit):
                    if source_index and not capture.grab():
                        break
                    if source_index % stride:
                        continue
                    if source_index:
                        read, frame = capture.retrieve()
                        if not read:
                            raise ValueError("OpenCV could not decode a frame for the preview.")
                    if frame.shape[:2] != (source_height, source_width):
                        raise ValueError("The source video changes frame dimensions during preview.")
                    if width != source_width:
                        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                    write_frame(frame)

            _check_video_output(staged_preview, "preview")
            staged_preview.rename(output_path)
    finally:
        capture.release()


def _encode_video(capture, first_frame, fps, output, scratch_dir, progress, confidence, image_size, settings):
    height, width = first_frame.shape[:2]
    reported_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    total_frames = int(reported_frames) if math.isfinite(reported_frames) and reported_frames > 0 else 0
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml

    model = load_model()
    guardrail_model = load_guardrail_model()

    rail_score = settings.rail_confidence or confidence
    detector_floor = min(confidence, settings.pole_confidence or confidence, rail_score)
    config = YAML.load(check_yaml("botsort.yaml"))
    config.update(track_buffer=settings.buffer_frames(fps), with_reid=settings.reid,
                  track_high_thresh=min(.25, detector_floor), new_track_thresh=min(.25, detector_floor),
                  track_low_thresh=min(.1, detector_floor/2))
    tracker_path = scratch_dir / "survey_botsort.yaml"
    YAML.save(tracker_path, config)
    guardrail_tracker = (GuardrailVideoTracker(guardrail_model, settings, fps, rail_score)
                         if guardrail_model is not None else None)
    base_boxes = None

    def capture_detections(predictor):
        nonlocal base_boxes
        raw = predictor.results[0]
        base_boxes = raw.boxes
        predictor.results[0] = filter_base(raw, confidence, settings, guardrail_tracker is not None)

    if hasattr(model, "add_callback"):
        # Run before YOLO installs its tracking callback so disjoint rails remain
        # available even when the four-class tracker drops a detection.
        model.add_callback("on_predict_postprocess_end", capture_detections)
    tracks: dict[int, _Track] = {}
    frame_counts = dict.fromkeys(CLASS_NAMES.values(), 0)
    first_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
    if not math.isfinite(first_ms) or first_ms < 0:
        first_ms = 0
    frames_processed = 0
    time_s = 0.0

    with _video_encoder(output, width, height, fps) as write_frame:
        frame = first_frame
        while True:
            if frame.shape[:2] != (height, width):
                raise ValueError("The source video changes frame dimensions mid-recording.")
            if frames_processed:
                source_time = (capture.get(cv2.CAP_PROP_POS_MSEC) - first_ms) / 1000
                time_s = (
                    source_time if math.isfinite(source_time) and source_time > time_s
                    else time_s + 1 / fps
                )
            result = model.track(
                source=frame, tracker=str(tracker_path), persist=True, conf=detector_floor,
                iou=0.50, imgsz=image_size, verbose=False, device="cpu"
            )[0]
            if guardrail_tracker is None:
                _record_frame(result, frame, time_s, tracks, frame_counts, scratch_dir)
                annotated = result.plot()
            else:
                rails, tracked_rails = guardrail_tracker.track(frame, base_boxes, rail_score, image_size)
                if result.boxes is not None:
                    result = result[result.boxes.cls != GUARDRAIL_CLASS_ID]
                _record_frame(result, frame, time_s, tracks, frame_counts, scratch_dir)
                _record_frame(
                    tracked_rails, frame, time_s, tracks, frame_counts, scratch_dir,
                    track_id_offset=1_000_000,
                )
                annotated = rails.plot(img=result.plot())
            write_frame(annotated)
            frames_processed += 1
            if progress is not None:
                progress(frames_processed, total_frames)
            read, frame = capture.read()
            if not read:
                break

    return tracks, frame_counts, frames_processed


def process_video(
    input_path: Path,
    output_dir: Path,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    image_size: int = DEFAULT_INFERENCE_SIZE,
    progress: Callable[[int, int], None] | None = None,
    settings: SurveySettings = SurveySettings(),
) -> VideoResult:
    """Make a browser-playable annotated video and evidence for human review."""
    validate_confidence(confidence)
    if not isinstance(image_size, int) or image_size not in INFERENCE_SIZES:
        supported_sizes = ", ".join(map(str, INFERENCE_SIZES))
        raise ValueError(f"Choose a supported model input size ({supported_sizes}).")
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = output_dir / "roadside_annotated.mp4"
    evidence_dir = output_dir / "evidence"
    if annotated_path.exists() or evidence_dir.exists():
        raise FileExistsError("Choose an unused output folder for each video.")
    evidence_dir.mkdir()

    capture = cv2.VideoCapture()
    try:
        if not capture.open(str(input_path)):
            raise ValueError("OpenCV could not open this video.")
        read, frame = capture.read()
        if not read:
            raise ValueError("OpenCV could not read any frames from this video.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0

        with TemporaryDirectory(prefix=".processing-", dir=output_dir) as staging:
            scratch_dir = Path(staging)
            temp_output = scratch_dir / "annotated.mp4"
            tracks, frame_counts, frames_processed = _encode_video(
                capture, frame, fps, temp_output, scratch_dir, progress, confidence, image_size, settings
            )
            _check_video_output(temp_output, "annotated video")
            candidates = _finalize_candidates(tracks, evidence_dir, settings)
            temp_output.rename(annotated_path)
        return VideoResult(annotated_path, candidates, frame_counts, frames_processed, fps, image_size, settings)
    except BaseException:
        shutil.rmtree(evidence_dir, ignore_errors=True)
        raise
    finally:
        capture.release()
