"""Load the four-class detector and process a single image."""

import math

import cv2
import numpy as np

from config.config import CLASS_NAMES, DEFAULT_CONFIDENCE, GUARDRAIL_CLASS_ID, GUARDRAIL_MODEL_PATH, MODEL_PATH


def validate_confidence(confidence: float) -> None:
    if not math.isfinite(confidence) or not 0 < confidence <= 1:
        raise ValueError("Confidence must be greater than zero and at most one.")


def load_model():
    """Create a detector with no prediction or tracking state."""
    from ultralytics import YOLO

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))
    if model.names != CLASS_NAMES:
        raise ValueError("The model's class IDs and labels differ from the project configuration.")
    return model


def load_guardrail_model():
    """Load the optional guardrail checkpoint with fresh tracking state."""
    if not GUARDRAIL_MODEL_PATH.is_file():
        return None
    from ultralytics import YOLO

    model = YOLO(str(GUARDRAIL_MODEL_PATH))
    if {key: name.casefold() for key, name in model.names.items()} != {0: "guardrail"}:
        raise ValueError("The guardrail checkpoint must contain one Guardrail class.")
    return model


class GuardrailVideoTracker:
    """Merge both models' guardrail detections before assigning track IDs."""

    def __init__(self, model):
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        self.model = model
        config = IterableSimpleNamespace(**YAML.load(check_yaml("botsort.yaml")))
        self.tracker = BOTSORT(args=config)

    def track(self, frame, base_boxes, confidence, image_size):
        import torch
        from ultralytics.utils.metrics import box_iou

        detected = self.model.predict(
            source=frame, conf=confidence, iou=0.50, imgsz=image_size, verbose=False, device="cpu"
        )[0]
        rail_boxes = detected.boxes.data.clone()
        rail_boxes[:, -1] = GUARDRAIL_CLASS_ID
        if base_boxes is not None:
            base_boxes = base_boxes[base_boxes.cls == GUARDRAIL_CLASS_ID]
            fallback = torch.cat((base_boxes.xyxy, base_boxes.conf[:, None], base_boxes.cls[:, None]), 1)
            if len(rail_boxes) and len(fallback):
                # Assign an overlapping section to the specialist. Keep the opposite side
                # and other disjoint sections offered by the general detector.
                overlaps = box_iou(fallback[:, :4], rail_boxes[:, :4])
                fallback = fallback[~(overlaps > 0.35).any(1)]
            rail_boxes = torch.cat((rail_boxes, fallback))

        detected.names = CLASS_NAMES
        detected.update(boxes=rail_boxes)
        active_tracks = self.tracker.update(detected.boxes.numpy(), img=frame)
        tracked = detected.new()
        if len(active_tracks):
            tracked.update(boxes=torch.as_tensor(active_tracks[:, :-1]))
        return detected, tracked


def detect_image(
    image_bytes: bytes, confidence: float = DEFAULT_CONFIDENCE
) -> tuple[bytes, dict[str, int]]:
    """Return an annotated JPEG and detection counts by class."""
    validate_confidence(confidence)
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")
    try:
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError("OpenCV could not decode the image.") from error
    if image is None:
        raise ValueError("OpenCV could not decode the image.")

    model = load_model()
    result = model.predict(
        source=image, conf=confidence, iou=0.50, device="cpu", verbose=False
    )[0]
    counts = dict.fromkeys(CLASS_NAMES.values(), 0)
    if result.boxes is not None:
        for class_id in result.boxes.cls.int().tolist():
            counts[CLASS_NAMES[class_id]] += 1

    encoded, jpeg = cv2.imencode(".jpg", result.plot())
    if not encoded:
        raise RuntimeError("OpenCV could not encode the annotated image.")
    return jpeg.tobytes(), counts
