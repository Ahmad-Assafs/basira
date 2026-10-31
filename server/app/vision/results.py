"""What the vision models found in a frame."""

from dataclasses import dataclass

Box = tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels of the kept frame


@dataclass(frozen=True)
class TextItem:
    text: str
    confidence: float
    box: Box
    language: str  # "ar" or "en", from the characters in the text


@dataclass(frozen=True)
class DetectedObject:
    label: str
    confidence: float
    box: Box
    position: str  # "left", "center" or "right" third of the frame
    area: float  # Fraction of the frame the box covers, 0-1: bigger usually means closer


@dataclass(frozen=True)
class FrameAnalysis:
    texts: tuple[TextItem, ...]
    objects: tuple[DetectedObject, ...]
    ocr_ms: float
    detect_ms: float
