"""Improves dark, low-contrast and slightly soft frames before analysis (OCR, objects)."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from app.frames.quality import FrameMetrics


@dataclass(frozen=True)
class EnhanceConfig:
    dark_below: float = 90.0  # Brightness under this gets gamma-brightened
    target_brightness: float = 120.0
    low_contrast_below: float = 30.0  # Contrast under this gets CLAHE (normal photos are ~40-70)
    soft_below: float = 250.0  # Sharpness under this (but above the reject limit) gets sharpened


def adjust_gamma(image: np.ndarray, brightness: float, target: float) -> np.ndarray:
    """Brightens dark regions more than bright ones, unlike adding a constant."""
    mean = min(max(brightness, 1.0), 254.0) / 255.0
    gamma = math.log(target / 255.0) / math.log(mean)
    gamma = min(max(gamma, 0.3), 1.0)
    table = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(image, table)


def clahe(image: np.ndarray) -> np.ndarray:
    """Local contrast boost on the lightness channel only, so colours stay natural."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)


def unsharp_mask(image: np.ndarray, amount: float = 1.0, sigma: float = 1.5) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)


def needs_lighting_fix(metrics: FrameMetrics, config: EnhanceConfig) -> bool:
    return metrics.brightness < config.dark_below or metrics.contrast < config.low_contrast_below


def correct_lighting(image: np.ndarray, metrics: FrameMetrics, config: EnhanceConfig) -> tuple[np.ndarray, list[str]]:
    """Fixes dark and flat frames. Returns the image and the names of the steps applied."""
    steps: list[str] = []
    if metrics.brightness < config.dark_below:
        image = adjust_gamma(image, metrics.brightness, config.target_brightness)
        steps.append("brighten")
    if metrics.contrast < config.low_contrast_below or steps:
        # Brightening flattens contrast, so CLAHE always follows it
        image = clahe(image)
        steps.append("contrast")
    return image, steps


def sharpen_if_soft(image: np.ndarray, metrics: FrameMetrics, config: EnhanceConfig) -> tuple[np.ndarray, list[str]]:
    if metrics.sharpness < config.soft_below:
        return unsharp_mask(image), ["sharpen"]
    return image, []
