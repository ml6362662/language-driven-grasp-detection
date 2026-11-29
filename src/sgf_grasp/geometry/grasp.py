"""Geometry primitives for planar parallel-jaw grasps.

The Grasp-Anything row convention used here is ``[score, x, y, w, h, theta]``
with ``theta`` in degrees. Internally, angles are normalized to ``[-90, 90)``
because a parallel-jaw grasp is invariant to a 180-degree rotation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


def normalize_angle_deg(angle: float) -> float:
    """Normalize a parallel-jaw grasp angle to ``[-90, 90)`` degrees."""

    return float((angle + 90.0) % 180.0 - 90.0)


def angle_distance_deg(first: float, second: float) -> float:
    """Return the smallest angle difference under 180-degree symmetry."""

    return abs(normalize_angle_deg(first - second))


@dataclass(frozen=True)
class GraspRectangle:
    """A 2D rotated grasp rectangle in image coordinates."""

    x: float
    y: float
    w: float
    h: float
    theta_deg: float
    score: float = 1.0

    def __post_init__(self) -> None:
        if self.w <= 0 or self.h <= 0:
            raise ValueError(f"Grasp dimensions must be positive, got w={self.w}, h={self.h}")
        object.__setattr__(self, "theta_deg", normalize_angle_deg(self.theta_deg))

    @classmethod
    def from_grasp_anything(cls, row: Sequence[float]) -> GraspRectangle:
        """Create a rectangle from ``[score, x, y, w, h, theta]``."""

        if len(row) != 6:
            raise ValueError(f"Expected six values, got {len(row)}")
        score, x, y, width, height, theta = (float(value) for value in row)
        # The public LGD loader negates the dataset angle when converting it to
        # image coordinates. Keep that behavior explicit and tested here.
        return cls(x=x, y=y, w=width, h=height, theta_deg=-theta, score=score)

    def corners(self) -> np.ndarray:
        """Return the four rectangle corners as an ``(4, 2)`` xy array."""

        theta = np.deg2rad(self.theta_deg)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
            dtype=np.float32,
        )
        local = np.array(
            [
                [-self.w / 2.0, -self.h / 2.0],
                [self.w / 2.0, -self.h / 2.0],
                [self.w / 2.0, self.h / 2.0],
                [-self.w / 2.0, self.h / 2.0],
            ],
            dtype=np.float32,
        )
        return local @ rotation.T + np.array([self.x, self.y], dtype=np.float32)

    def scaled(self, factor: float) -> GraspRectangle:
        """Scale coordinates and dimensions by a uniform image resize factor."""

        if factor <= 0:
            raise ValueError(f"Scale factor must be positive, got {factor}")
        return GraspRectangle(
            x=self.x * factor,
            y=self.y * factor,
            w=self.w * factor,
            h=self.h * factor,
            theta_deg=self.theta_deg,
            score=self.score,
        )

    def compact(self, length_fraction: float = 1.0 / 3.0) -> GraspRectangle:
        """Return the central target region used for dense quality supervision."""

        if not 0.0 < length_fraction <= 1.0:
            raise ValueError("length_fraction must be in (0, 1]")
        return GraspRectangle(
            self.x,
            self.y,
            self.w * length_fraction,
            self.h,
            self.theta_deg,
            self.score,
        )


def rotated_iou(first: GraspRectangle, second: GraspRectangle) -> float:
    """Compute exact polygon IoU for two rotated rectangles."""

    polygon_a = first.corners().astype(np.float32)
    polygon_b = second.corners().astype(np.float32)
    area_a = abs(float(cv2.contourArea(polygon_a)))
    area_b = abs(float(cv2.contourArea(polygon_b)))
    intersection, _ = cv2.intersectConvexConvex(polygon_a, polygon_b)
    intersection = max(0.0, float(intersection))
    union = area_a + area_b - intersection
    return 0.0 if union <= 0.0 else intersection / union


def is_successful_grasp(
    prediction: GraspRectangle,
    ground_truth: Sequence[GraspRectangle],
    iou_threshold: float = 0.25,
    angle_threshold_deg: float = 30.0,
) -> bool:
    """Apply the standard rotated-IoU and angle-offset success criterion."""

    for target in ground_truth:
        if angle_distance_deg(prediction.theta_deg, target.theta_deg) >= angle_threshold_deg:
            continue
        if rotated_iou(prediction, target) > iou_threshold:
            return True
    return False


def draw_dense_targets(
    grasps: Sequence[GraspRectangle],
    image_shape: tuple[int, int],
    compact_fraction: float = 1.0 / 3.0,
    size_normalizer: float | None = None,
) -> dict[str, np.ndarray]:
    """Rasterize grasps into quality, angle, width, and height target maps."""

    height, width = image_shape
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image shape: {image_shape}")
    normalizer = float(size_normalizer or max(height, width))
    if normalizer <= 0:
        raise ValueError("size_normalizer must be positive")

    targets = {
        "quality": np.zeros(image_shape, dtype=np.float32),
        "cos": np.zeros(image_shape, dtype=np.float32),
        "sin": np.zeros(image_shape, dtype=np.float32),
        "width": np.zeros(image_shape, dtype=np.float32),
        "height": np.zeros(image_shape, dtype=np.float32),
    }
    for grasp in grasps:
        polygon = np.rint(grasp.compact(compact_fraction).corners()).astype(np.int32)
        mask = np.zeros(image_shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, polygon, color=1)
        selected = mask.astype(bool)
        theta = np.deg2rad(grasp.theta_deg)
        targets["quality"][selected] = 1.0
        targets["cos"][selected] = np.cos(2.0 * theta)
        targets["sin"][selected] = np.sin(2.0 * theta)
        targets["width"][selected] = grasp.w / normalizer
        targets["height"][selected] = grasp.h / normalizer
    return targets


def decode_dense_prediction(
    quality: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    width: np.ndarray,
    height: np.ndarray,
    size_normalizer: float | None = None,
) -> GraspRectangle:
    """Decode the top-1 grasp from dense prediction maps."""

    arrays = [quality, cos, sin, width, height]
    if any(array.shape != quality.shape for array in arrays):
        raise ValueError("All dense prediction maps must have the same shape")
    if quality.ndim != 2:
        raise ValueError(f"Expected 2D maps, got shape {quality.shape}")

    row, column = np.unravel_index(int(np.argmax(quality)), quality.shape)
    theta = 0.5 * np.arctan2(float(sin[row, column]), float(cos[row, column]))
    normalizer = float(size_normalizer or max(quality.shape))
    grasp_width = max(float(width[row, column]) * normalizer, 1e-6)
    grasp_height = max(float(height[row, column]) * normalizer, 1e-6)
    return GraspRectangle(
        x=float(column),
        y=float(row),
        w=grasp_width,
        h=grasp_height,
        theta_deg=float(np.rad2deg(theta)),
        score=float(quality[row, column]),
    )
