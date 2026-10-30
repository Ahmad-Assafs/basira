"""Image quality measurements used to decide which frames are worth keeping.

All metrics are computed on a copy resized to ANALYSIS_WIDTH, so thresholds
mean the same thing whatever resolution the phone streams at.
"""

from dataclasses import dataclass

import cv2
import numpy as np

ANALYSIS_WIDTH = 640


@dataclass(frozen=True)
class FrameMetrics:
    sharpness: float  # Variance of the Laplacian: low = blurry
    brightness: float  # Mean gray level, 0-255
    contrast: float  # Standard deviation of gray levels
    edge_density: float  # Fraction of edge pixels, 0-1: low = blank wall, covered lens
    dhash: int  # 64-bit perceptual hash, for spotting near-duplicate frames


def to_analysis_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape
    if width != ANALYSIS_WIDTH:
        new_height = max(1, round(height * ANALYSIS_WIDTH / width))
        interpolation = cv2.INTER_AREA if width > ANALYSIS_WIDTH else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (ANALYSIS_WIDTH, new_height), interpolation=interpolation)
    return gray


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def edge_density(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    return float(np.count_nonzero(edges)) / edges.size


def dhash(gray: np.ndarray, hash_size: int = 8) -> int:
    """Difference hash: compares neighbouring pixels of a tiny thumbnail.

    Similar-looking frames get hashes that differ in only a few bits, even with
    small changes in lighting, noise or compression.
    """
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def measure(image: np.ndarray) -> FrameMetrics:
    gray = to_analysis_gray(image)
    return FrameMetrics(
        sharpness=sharpness(gray),
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        edge_density=edge_density(gray),
        dhash=dhash(gray),
    )
