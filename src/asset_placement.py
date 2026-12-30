"""Estimate an asset's encounter time and road side from its tracked boxes."""

from dataclasses import dataclass
from typing import Literal

MAP_ASSET_CLASSES = ("Light Pole", "Speed Breaker", "Zebra Crossing")
RoadSide = Literal["left", "right", "unknown"]


@dataclass(frozen=True)
class AssetPlacement:
    time_s: float | None
    road_side: RoadSide = "unknown"


@dataclass
class PlacementEvidence:
    closest_time_s: float | None = None
    closest_bottom: float = 0
    pole_samples: int = 0
    left_samples: int = 0
    right_samples: int = 0

    def observe(self, class_name: str, box: list[float], time_s: float, width: int, height: int) -> None:
        left, top, right, bottom = box
        center = (left + right) / (2 * width)
        bottom_fraction = bottom / height
        if class_name == "Light Pole":
            self.pole_samples += 1
            self.left_samples += center < 0.40
            self.right_samples += center > 0.60
            box_height = bottom - top
            if box_height < max(0.12 * height, 1.25 * (right - left)) or not 0.56 <= bottom_fraction < 0.98:
                return
        elif not (bottom_fraction >= 0.78 and left <= 0.55 * width and right >= 0.45 * width):
            return

        if bottom_fraction > self.closest_bottom:
            self.closest_bottom = bottom_fraction
            self.closest_time_s = time_s

    def combine(self, other: "PlacementEvidence") -> None:
        if other.closest_bottom > self.closest_bottom:
            self.closest_bottom = other.closest_bottom
            self.closest_time_s = other.closest_time_s
        self.pole_samples += other.pole_samples
        self.left_samples += other.left_samples
        self.right_samples += other.right_samples

    def estimate(self) -> AssetPlacement | None:
        side: RoadSide = "unknown"
        if self.pole_samples >= 3:
            if self.left_samples >= 0.8 * self.pole_samples:
                side = "left"
            elif self.right_samples >= 0.8 * self.pole_samples:
                side = "right"
        if self.closest_time_s is None and side == "unknown":
            return None
        return AssetPlacement(self.closest_time_s, side)
