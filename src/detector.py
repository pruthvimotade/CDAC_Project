"""Load the four-class detector and process a single image."""

import math
from collections import deque

import cv2
import numpy as np

from config.config import CLASS_NAMES, DEFAULT_CONFIDENCE, GUARDRAIL_CLASS_ID, GUARDRAIL_MODEL_PATH, MODEL_PATH
from src.survey_filters import SurveySettings, accept_rail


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

    def __init__(self, model, settings=SurveySettings(), fps=30, confidence=.30):
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        self.settings = settings
        self.model = model
        config = IterableSimpleNamespace(**YAML.load(check_yaml("botsort.yaml")))
        # Only this tracker sees guardrails. Permit confirmed low-score rails
        # to start a track without changing the four-class BoT-SORT settings.
        config.track_buffer = settings.buffer_frames(fps)
        config.track_high_thresh = config.new_track_thresh = min(.14 if settings.recover_rails else .20, confidence)
        config.track_low_thresh = min(.1, confidence / 2)
        config.fuse_score = False
        self.tracker = BOTSORT(args=config)
        self.history = deque(maxlen=2)
        self.aux = None

    def _extra_rails(self, frame, threshold):
        """Independent predictor so extra passes never advance the main tracker."""
        h, w = frame.shape[:2]
        if self.aux is None:
            self.aux = load_model()
        y0, y1 = int(.23*h), int(.82*h)
        # Mirror the right roadside into the specialist's left-side view.
        # Both orientations vote only once per frame in _confirm.
        right = frame[y0:y1, w-int(.56*w):]
        views = [(frame[y0:y1, :int(.56*w)], False, False, (512, 960)),
                 (right, True, False, (512,)),
                 (cv2.flip(right, 1), True, True, (512,))]
        for crop, is_right, mirrored, sizes in views:
            for size in sizes:
                result = self.model.predict(source=crop, conf=max(.10, threshold - .06),
                                            iou=.5, imgsz=size, verbose=False, device="cpu")[0]
                found = False
                for box in result.boxes.data.clone():
                    width, height = float(box[2]-box[0]), float(box[3]-box[1])
                    if box[4] < threshold and (width < 2*height or width < .16*w):
                        continue
                    if mirrored:
                        box[[0, 2]] = w - box[[2, 0]]
                    elif is_right:
                        box[[0, 2]] += w - crop.shape[1]
                    box[[1, 3]] += y0
                    box[-1] = GUARDRAIL_CLASS_ID
                    found |= float(box[4]) >= threshold
                    yield box
                if found:
                    break
        # A tighter roadside view can resolve thin segments in low light.
        # It contributes proposals only, even when the score is high.
        if self.settings.recover_rails:
            top, left = int(.30*h), w//2
            detail = frame[top:int(.74*h), left:]
            result = self.model.predict(source=detail, conf=max(.10, threshold-.06),
                                        iou=.5, imgsz=960, verbose=False, device="cpu")[0]
            for box in result.boxes.data.clone():
                if float(box[2]-box[0]) < max(.16*w, 2*float(box[3]-box[1])):
                    continue
                box[[0, 2]] += left
                box[[1, 3]] += top
                box[-1] = GUARDRAIL_CLASS_ID
                yield box
        views = [(frame, 0, 0, 640), (frame, 0, 0, 512),
                 (frame[y0:y1, int(.44*w):], int(.44*w), y0, 640)]
        for view, x, y, size in views:
            result = self.aux.predict(source=view, classes=[GUARDRAIL_CLASS_ID],
                                      conf=threshold, iou=.5, imgsz=size, verbose=False, device="cpu")[0]
            for box in result.boxes.data.clone():
                box[[0, 2]] += x
                box[[1, 3]] += y
                yield box

    def _confirm(self, primary, proposals, threshold=.20):
        """Require spatial support in another recent frame for extra boxes."""
        import torch
        from ultralytics.utils.metrics import box_iou

        # A crop can report a small section wholly inside a full-length
        # rail. IoU alone is low in that case and creates competing IDs.
        def duplicate(row, others):
            if not others:
                return False
            boxes = torch.stack(others)[:, :4]
            lo = torch.maximum(row[:2], boxes[:, :2])
            hi = torch.minimum(row[2:4], boxes[:, 2:])
            intersection = (hi - lo).clamp(min=0).prod(1)
            smaller = torch.minimum((row[2:4]-row[:2]).prod(), (boxes[:, 2:]-boxes[:, :2]).prod(1))
            return bool(((intersection >= .85*smaller) | (box_iou(row[None, :4], boxes)[0] > .35)).any())

        strong = []
        for box in primary:
            if not duplicate(box, strong):
                strong.append(box)
        primary = torch.stack(strong) if strong else primary[:0]
        kept = []
        for box in sorted(proposals, key=lambda row: float(row[4]), reverse=True):
            if not duplicate(box, strong + kept):
                kept.append(box)
        current = torch.stack(kept) if kept else primary[:0]
        previous = tuple(self.history)
        self.history.append(torch.cat([primary, current]))
        if not previous or not len(current):
            return primary
        support = sum((box_iou(current[:, :4], old[:, :4]) >= .35).any(dim=1)
                      .int() for old in previous)
        needed = 1 + (current[:, 4] < threshold).int()
        return torch.cat([primary, current[support >= needed]])

    def track(self, frame, base_boxes, confidence, image_size):
        import torch

        # At the default slider value the specialist searches down to 0.20.
        threshold = min(confidence, max(.20, round(confidence - .10, 4)))
        detected = self.model.predict(
            source=frame, conf=max(.10, threshold-.06) if self.settings.recover_rails else threshold, iou=0.50, imgsz=image_size, verbose=False, device="cpu"
        )[0]
        rail_boxes = detected.boxes.data.clone()
        rail_boxes[:, -1] = GUARDRAIL_CLASS_ID
        proposals = list(rail_boxes[rail_boxes[:, 4] < confidence])
        rail_boxes = rail_boxes[rail_boxes[:, 4] >= confidence]
        if base_boxes is not None:
            base_boxes = base_boxes[(base_boxes.cls == GUARDRAIL_CLASS_ID) & (base_boxes.conf >= confidence)]
            fallback = torch.cat((base_boxes.xyxy, base_boxes.conf[:, None], base_boxes.cls[:, None]), 1)
            # Specialist rows have priority in _confirm after masking.
            rail_boxes = torch.cat((rail_boxes, fallback))

        h, w = frame.shape[:2]
        # The extra mirrored/cropped searches are useful for difficult rails,
        # but they add several CPU model passes per frame. Keep the normal
        # survey fast and opt into them only with the explicit recovery toggle.
        if self.settings.recover_rails and w >= 640 and h >= 360:
            proposals.extend(self._extra_rails(frame, threshold))
        # Apply exclusions to every source before it can confirm a later box.
        def allowed(row):
            return accept_rail(frame, row[:4].tolist(), self.settings)

        rail_boxes = rail_boxes[[i for i, row in enumerate(rail_boxes) if allowed(row)]]
        rail_boxes = self._confirm(rail_boxes, filter(allowed, proposals), threshold)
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
