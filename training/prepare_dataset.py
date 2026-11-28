"""Combine the four CDAC Roboflow exports into a YOLO detection dataset."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from config.config import CLASS_NAMES


SOURCES = {
    0: "Zebra Crossing.v5-zebra_crossing_v1.yolov8",
    1: "Guardrails.v6-guardrail_v1.yolov8",
    2: "Light Pole.v4-light_pole_v1.yolov8",
    3: "Speed breaker.v8-speed_breaker_v1.yolov8",
}
# Preserve the held-out image when its source or exact bytes occur in more than one split.
SPLITS = ("test", "valid", "train")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class Sample:
    class_id: int
    split: str
    image: Path
    boxes: tuple[str, ...]
    digest: str

    @property
    def source_key(self) -> tuple[int, str]:
        # Roboflow assigns a different suffix to each version of the same source.
        return self.class_id, self.image.stem.split(".rf.", 1)[0]


def read_boxes(path: Path, class_id: int) -> tuple[str, ...]:
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            coordinates = [float(value) for value in fields[1:]]
            if fields[0] != "0" or not all(0 <= value <= 1 for value in coordinates):
                raise ValueError("expected source class 0 and normalized coordinates")
            if len(coordinates) == 4:
                cx, cy, width, height = coordinates
                x1, x2 = cx - width / 2, cx + width / 2
                y1, y2 = cy - height / 2, cy + height / 2
            elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
                xs, ys = coordinates[::2], coordinates[1::2]
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
            else:
                raise ValueError("expected four box values or at least three polygon vertices")
            if not (-1e-6 <= x1 < x2 <= 1.000001 and -1e-6 <= y1 < y2 <= 1.000001):
                raise ValueError("invalid box bounds")
            x1, x2 = max(0, x1), min(1, x2)
            y1, y2 = max(0, y1), min(1, y2)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        box = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        boxes.append(f"{class_id} " + " ".join(f"{value:.9f}" for value in box))
    return tuple(boxes)


def find_samples(root: Path) -> list[Sample]:
    samples = []
    for split in SPLITS:
        for class_id, source in SOURCES.items():
            folder = root / source / split
            image_dir, label_dir = folder / "images", folder / "labels"
            images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
            labels = {path.stem: path for path in label_dir.glob("*.txt")}
            stems = {image.stem for image in images}
            if not images or len(stems) != len(images) or stems != labels.keys():
                raise ValueError(
                    f"{folder}: expected one label file per image. "
                    f"Missing labels: {len(stems - labels.keys())}. "
                    f"Unpaired labels: {len(labels.keys() - stems)}."
                )
            for image in images:
                samples.append(Sample(
                    class_id,
                    split,
                    image,
                    read_boxes(labels[image.stem], class_id),
                    hashlib.sha256(image.read_bytes()).hexdigest(),
                ))
    return samples


def prepare(source: Path, output: Path) -> dict:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. Already exists: {output}")
    samples = find_samples(source)
    kept_sources: dict[tuple[int, str], str] = {}
    kept_images: dict[str, Sample] = {}
    counts = {split: Counter({name: 0 for name in CLASS_NAMES.values()}) for split in SPLITS}
    objects = {split: counts[split].copy() for split in SPLITS}
    negatives: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    label_disagreements = []

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        for split in SPLITS:
            for kind in ("images", "labels"):
                (staging / split / kind).mkdir(parents=True)
        for sample in samples:
            if kept_sources.setdefault(sample.source_key, sample.split) != sample.split:
                dropped["same_source_in_held_out_split"] += 1
                continue
            previous = kept_images.get(sample.digest)
            if previous is not None:
                dropped["identical_image"] += 1
                if sorted(previous.boxes) != sorted(sample.boxes):
                    label_disagreements.append([str(previous.image), str(sample.image)])
                continue
            kept_images[sample.digest] = sample
            split_dir = staging / sample.split
            name = f"{sample.class_id}_{sample.image.name}"
            shutil.copyfile(sample.image, split_dir / "images" / name)
            text = "\n".join(sample.boxes) + "\n" if sample.boxes else ""
            (split_dir / "labels" / Path(name).with_suffix(".txt")).write_text(text, encoding="utf-8")
            class_name = CLASS_NAMES[sample.class_id]
            counts[sample.split][class_name] += 1
            objects[sample.split][class_name] += len(sample.boxes)
            if not sample.boxes:
                negatives[sample.split] += 1

        report = {
            "input_images": len(samples),
            "images_by_split_and_class": counts,
            "boxes_by_split_and_class": objects,
            "negative_images_by_split": negatives,
            "dropped_images": dropped,
            "duplicate_label_disagreements": label_disagreements,
        }
        yaml = (
            "train: train/images\nval: valid/images\ntest: test/images\n"
            f"names: {json.dumps(list(CLASS_NAMES.values()))}\n"
        )
        (staging / "data.yaml").write_text(yaml, encoding="utf-8")
        (staging / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing the original four Roboflow exports")
    parser.add_argument("output", type=Path, help="new directory for the combined dataset")
    args = parser.parse_args()
    try:
        report = prepare(args.source, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Created {args.output.resolve() / 'data.yaml'}")
    for split, counts in report["images_by_split_and_class"].items():
        print(f"{split}: {sum(counts.values()):,} images ({dict(counts)})")
    print(f"Excluded duplicate or overlapping images: {dict(report['dropped_images'])}")


if __name__ == "__main__":
    main()
