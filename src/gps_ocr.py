"""Offline glyph OCR for the monospaced F7N Elite speed and GPS overlay."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


_CROP_WIDTH = 978
_CROP_HEIGHT = 50
_DIGIT_CENTRES = (20, 46, 72, 280, 306, 358, 384, 410, 436, 540, 566, 618, 644, 670, 696)
# Glyph prototypes are stored in the order K, M, /, H, N, :, ., E.
# Check the overlay's markers before reading the digits in each field.
_MARKER_CENTRES = (98, 124, 150, 176, 228, 254, 332, 488, 514, 592)
_MARKER_LABELS = (0, 1, 2, 3, 4, 5, 6, 7, 5, 6)
_MARKER_CUTOFFS = (0.88, 0.88, 0.82, 0.88, 0.88, 0.75, 0.75, 0.88, 0.75, 0.75)
_DIGIT_SCORE_MIN = 0.86
_DIGIT_MARGIN_MIN = 0.08
_TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "assets" / "gps-f7n-glyphs.npz"


def _unit_vectors(glyphs: np.ndarray) -> np.ndarray:
    rows = glyphs.reshape(len(glyphs), -1).astype(np.float32, copy=False)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.maximum(norms, 1e-6)


def _shifted_templates(glyphs: np.ndarray) -> np.ndarray:
    return _unit_vectors(np.concatenate([np.roll(glyphs, shift, axis=2) for shift in (0, -1, 1, -2, 2)]))


@lru_cache(maxsize=1)
def _templates() -> tuple[np.ndarray, np.ndarray]:
    try:
        with np.load(_TEMPLATE_PATH, allow_pickle=False) as data:
            return _shifted_templates(data["digits"]), _shifted_templates(data["markers"])
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"Could not load the dashcam glyph templates at {_TEMPLATE_PATH}.") from error


def _glyph_vectors(channel: np.ndarray, centres: tuple[int, ...]) -> np.ndarray:
    glyphs = np.stack([channel[4:46, x - 12:x + 12] for x in centres])
    # Restrict matching to the bright overlay strokes and suppress dark road pixels.
    features = np.clip((glyphs.astype(np.float32) - 135) / 45, 0, 1)
    return _unit_vectors(features)


def _match_scores(features: np.ndarray, templates: np.ndarray, labels: int) -> np.ndarray:
    similarities = cv2.gemm(features, templates, 1, None, 0, flags=cv2.GEMM_2_T)
    return similarities.reshape(len(features), -1, labels).max(axis=1)


def read_overlay_text(crop: np.ndarray) -> str:
    """Recognize each readable field in the F7N Elite N/E overlay.

    The crop should tightly contain the overlay. The profile reads two degree
    digits and four decimal digits for each coordinate. The crop is scaled to
    the reference dimensions before matching. Fields that cannot be read are
    omitted.
    """
    if crop.size == 0:
        return ""
    if crop.shape[:2] != (_CROP_HEIGHT, _CROP_WIDTH):
        crop = cv2.resize(crop, (_CROP_WIDTH, _CROP_HEIGHT))
    channel = crop if crop.ndim == 2 else crop[:, :, 1]
    digit_templates, marker_templates = _templates()

    markers = _match_scores(_glyph_vectors(channel, _MARKER_CENTRES), marker_templates, 8)
    marker_ok = markers[np.arange(len(_MARKER_LABELS)), _MARKER_LABELS] >= _MARKER_CUTOFFS
    scores = _match_scores(_glyph_vectors(channel, _DIGIT_CENTRES), digit_templates, 10)
    best_digits = scores.argmax(axis=1)
    top_two = np.partition(scores, -2, axis=1)[:, -2:]
    digit_ok = (top_two[:, 1] >= _DIGIT_SCORE_MIN) & (top_two[:, 1] - top_two[:, 0] >= _DIGIT_MARGIN_MIN)
    fields = []
    digits = "".join(map(str, best_digits))
    if marker_ok[:4].all() and digit_ok[:3].all():
        fields.append(f"{digits[:3]}KM/H")
    if marker_ok[4:7].all() and digit_ok[3:9].all():
        fields.append(f"N:{digits[3:5]}.{digits[5:9]}")
    if marker_ok[7:].all() and digit_ok[9:].all():
        fields.append(f"E:{digits[9:11]}.{digits[11:15]}")
    return " ".join(fields)
