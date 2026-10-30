"""Synthetic test images: a busy 'scene' and degraded versions of it."""

import cv2
import numpy as np


def scene(seed: int = 0, width: int = 1280, height: int = 720) -> np.ndarray:
    """Random rectangles, circles and text on a mid-gray background, like a sign or a room."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 110, dtype=np.uint8)
    for _ in range(25):
        x1, y1 = int(rng.integers(0, width)), int(rng.integers(0, height))
        x2, y2 = x1 + int(rng.integers(40, 300)), y1 + int(rng.integers(40, 300))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        if rng.random() < 0.5:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
        else:
            cv2.circle(image, (x1, y1), int(rng.integers(20, 120)), color, -1)
    for i in range(4):
        cv2.putText(image, f"EXIT {seed}-{i}", (60, 150 + i * 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
    return image


def blurred(image: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


def darkened(image: np.ndarray, factor: float) -> np.ndarray:
    return (image.astype(np.float32) * factor).astype(np.uint8)


def with_noise(image: np.ndarray, sigma: float = 4.0, seed: int = 1) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, sigma, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def blank(value: int = 128, width: int = 1280, height: int = 720) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)
