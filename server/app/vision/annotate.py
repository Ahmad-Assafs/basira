"""Draws OCR and object boxes on a frame, for checking results by eye."""

import cv2
import numpy as np

from app.vision.results import FrameAnalysis

OBJECT_COLOR = (0, 200, 0)  # Green (BGR)
TEXT_COLOR = (255, 140, 0)  # Blue


def _label(image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y = max(y, h + 6)
    cv2.rectangle(image, (x, y - h - 6), (x + w + 6, y), color, -1)
    cv2.putText(image, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def annotate(image: np.ndarray, analysis: FrameAnalysis) -> np.ndarray:
    out = image.copy()
    for obj in analysis.objects:
        x1, y1, x2, y2 = obj.box
        cv2.rectangle(out, (x1, y1), (x2, y2), OBJECT_COLOR, 2)
        _label(out, f"{obj.label} {obj.confidence:.2f}", x1, y1, OBJECT_COLOR)
    for i, item in enumerate(analysis.texts, start=1):
        x1, y1, x2, y2 = item.box
        cv2.rectangle(out, (x1, y1), (x2, y2), TEXT_COLOR, 2)
        # OpenCV can't draw Arabic letters; Arabic text is listed in /frames instead
        caption = item.text if item.language == "en" and item.text.isascii() else f"text {i} ({item.language})"
        _label(out, caption[:40], x1, y2 + 22, TEXT_COLOR)
    return out
