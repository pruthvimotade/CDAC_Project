"""Load the four-class detector and process a single image."""

import math

import cv2
import numpy as np

from config.config import CLASS_NAMES, DEFAULT_CONFIDENCE, MODEL_PATH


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
