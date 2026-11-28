"""Process a dashcam clip or a folder of clips without starting Streamlit."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from uuid import uuid4

from config.config import CLASS_NAMES, DEFAULT_CONFIDENCE, DEFAULT_INFERENCE_SIZE, INFERENCE_SIZES

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def process_clip(
    video: Path, output_dir: Path, confidence: float, *, image_size: int = DEFAULT_INFERENCE_SIZE
):
    from src.inventory import inventory_csv
    from src.video_processor import process_video

    result = process_video(video, output_dir, confidence=confidence, image_size=image_size)
    output_dir.joinpath("asset_candidates.csv").write_text(
        inventory_csv(result.candidates), encoding="utf-8"
    )
    return result


def process_folder(
    clips: list[Path], output_dir: Path, confidence: float, *, image_size: int = DEFAULT_INFERENCE_SIZE
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(CLASS_NAMES.values())
    failures = 0
    report_path = output_dir / "batch_summary.csv"
    with report_path.open("x", newline="", encoding="utf-8") as report:
        writer = csv.writer(report)
        writer.writerow(["clip", "output_folder", "status", "frames", *class_names, "error"])
        for index, clip in enumerate(clips, 1):
            folder = output_dir / f"{index:02d}-{clip.stem}"
            try:
                result = process_clip(clip, folder, confidence, image_size=image_size)
            except ImportError:
                raise
            except (OSError, RuntimeError, ValueError) as error:
                failures += 1
                writer.writerow([clip.name, folder.name, "failed", "", *[""] * len(class_names), str(error)])
                print(f"Could not process {clip.name}: {error}", file=sys.stderr)
            else:
                counts = Counter(candidate.class_name for candidate in result.candidates)
                writer.writerow([
                    clip.name, folder.name, "needs_review", result.frames_processed,
                    *(counts[name] for name in class_names), "",
                ])
                print(f"[{index}/{len(clips)}] {clip.name} produced {len(result.candidates)} candidates.")
            report.flush()
    print(f"Batch summary saved to {report_path}")
    return int(failures > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="original dashcam video or a directory of videos")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="directory for this run; defaults to a new folder under output_videos",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="YOLO confidence threshold used to generate candidates",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        choices=INFERENCE_SIZES,
        default=DEFAULT_INFERENCE_SIZE,
        help=f"model input size in pixels (default {DEFAULT_INFERENCE_SIZE})",
    )
    args = parser.parse_args()
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be greater than 0 and at most 1")
    clips = None
    if args.video.is_dir():
        clips = sorted(
            (path for path in args.video.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS),
            key=lambda path: path.name.casefold(),
        )
        if not clips:
            parser.error(f"No supported videos found in {args.video}")
    elif not args.video.is_file():
        parser.error(f"Video file does not exist: {args.video}")

    output_dir = args.output_dir
    if output_dir is None:
        name = args.video.name if clips is not None else args.video.stem
        output_dir = Path("output_videos") / f"{name}-{uuid4().hex[:8]}"
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        parser.error(f"Choose an empty output directory: {output_dir}")

    try:
        if clips is not None:
            return process_folder(clips, output_dir, args.confidence, image_size=args.imgsz)
        result = process_clip(args.video, output_dir, args.confidence, image_size=args.imgsz)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Could not process video: {exc}", file=sys.stderr)
        return 1

    print(f"Processed {result.frames_processed} frames and found {len(result.candidates)} candidates.")
    print(f"Annotated video: {result.annotated_path}")
    print(f"Review candidates: {output_dir / 'asset_candidates.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
