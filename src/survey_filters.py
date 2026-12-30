"""Dashcam-specific checks applied before tracking. Coordinates are in source pixels."""
from dataclasses import dataclass
import math

import cv2

from config.config import GUARDRAIL_CLASS_ID

POLE = 2


@dataclass(frozen=True)
class SurveySettings:
    dashboard_fraction: float = .12
    rail_confidence: float | None = None
    pole_confidence: float | None = None
    check_reflections: bool = False
    check_poles: bool = False
    buffer_seconds: float = 2.0
    stitch: bool = True
    reid: bool = False
    recover_rails: bool = False

    def __post_init__(self):
        if not 0 <= self.dashboard_fraction <= .4:
            raise ValueError("Dashboard exclusion must be between 0 and 40 percent.")
        if not .25 <= self.buffer_seconds <= 5:
            raise ValueError("Tracking memory must be between 0.25 and 5 seconds.")
        for score in (self.rail_confidence, self.pole_confidence):
            if score is not None and not .1 <= score <= 1:
                raise ValueError("Class thresholds must be between 0.10 and 1.")

    def buffer_frames(self, fps):
        return max(1, round(self.buffer_seconds * fps))


def _vertical_support(frame, box, fraction):
    """Look for a near-vertical edge extending into the lower half of a suspect box."""
    x, y, r, b = map(round, box)
    patch = frame[max(y, 0):b, max(x, 0):r]
    h, w = patch.shape[:2]
    if min(w, h) < 8:
        return False
    scale = min(1., 480 / max(w, h))
    if scale < 1:
        patch = cv2.resize(patch, (max(1, round(w*scale)), max(1, round(h*scale))),
                           interpolation=cv2.INTER_AREA)
    h = patch.shape[0]
    minimum = max(5, math.ceil(fraction * h))
    edges = cv2.Canny(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 40, 110)
    lines = cv2.HoughLinesP(edges, 1, math.pi/180, max(5, minimum//2),
                            minLineLength=minimum, maxLineGap=max(2, h//12))
    if lines is None:
        return False
    return any(abs(x1-x2) <= .28 * abs(y1-y2) and max(y1, y2) >= .65*h
               for x1, y1, x2, y2 in lines.reshape(-1, 4))


def accept_pole(frame, box):
    x, y, r, b = box
    height, width = b-y, r-x
    if min(height, width) <= 0:
        return False
    # A fixture high above the road with no visible lower shaft is weak
    # evidence, even if a short mounting bracket makes the box look tall.
    h, w = frame.shape[:2]
    if b < .32*h and height < 3*width:
        return False
    if y <= 1 or x <= 1 or r >= w-1:
        return True
    if height < .65*width:
        return False
    if height >= 1.5*width:
        # Bright flyover lights can produce narrow vertical streaks. Look
        # for a continuing shaft below the glare, allowing for camera tilt.
        top = frame[round(y):round(y+.35*height), round(x):round(r)]
        if top.size and top.max() >= 225:
            hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
            glow = cv2.inRange(hsv, (6, 40, 210), (32, 255, 255))
            if cv2.countNonZero(glow) > .08 * glow.size:
                return _vertical_support(frame, (x, y+.25*height, r, b), .55)
        return True
    return _vertical_support(frame, box, .48)


def accept_rail(frame, box, settings):
    h, w = frame.shape[:2]
    x, y, r, b = box
    if r <= x or b <= y or (y+b)/2 >= h*(1-settings.dashboard_fraction):
        return False
    if not settings.check_reflections:
        return True
    # A windshield strip tends to span the camera, unlike a roadside rail.
    if y >= .70*h and x < .15*w and r > .85*w:
        return False
    # Check for posts only on ambiguous low horizontal bands. Distant rails
    # near the horizon often have no individually resolvable supports.
    if y >= .69*h and r-x >= 2*(b-y):
        return _vertical_support(frame, box, .32)
    return True


def filter_base(result, confidence, settings, separate_rails):
    """Keep detector features aligned with the rows passed to BoT-SORT."""
    boxes = result.boxes
    if boxes is None or not len(boxes):
        return result
    indices = []
    for i, (*box, score, cls) in enumerate(boxes.data.tolist()):
        if cls == GUARDRAIL_CLASS_ID:
            if separate_rails or not accept_rail(result.orig_img, box, settings):
                continue
            threshold = settings.rail_confidence or confidence
        elif cls == POLE:
            threshold = settings.pole_confidence or confidence
            if settings.check_poles and not accept_pole(result.orig_img, box):
                continue
        else:
            threshold = confidence
        if score >= threshold - 1e-7:
            indices.append(i)
    if len(indices) == len(boxes):
        return result
    filtered = result[indices]
    if getattr(result, "feats", None) is not None:
        filtered.feats = result.feats[indices]
    return filtered
