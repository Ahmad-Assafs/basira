"""Reads text in frames (signs, labels, door plates) with EasyOCR."""

import logging
import re
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.vision.results import TextItem

log = logging.getLogger(__name__)

ARABIC_CHARS = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
# Languages that get their own recognizer when combined with others. The Arabic
# model also reads Latin letters, but poorly ("BICYCLE" -> "RICYCIF").
DEDICATED_MODELS = ("en",)

# One reading from a recognizer: (corner points, text, confidence), as EasyOCR returns it
Reading = tuple[Sequence[Sequence[float]], str, float]


def detect_language(text: str) -> str:
    return "ar" if ARABIC_CHARS.search(text) else "en"


def quad_to_box(points: Sequence[Sequence[float]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def recognizer_groups(languages: Sequence[str]) -> list[list[str]]:
    """The main model reads all languages; each dedicated language also gets its own model."""
    groups = [list(languages)]
    if len(languages) > 1:
        groups += [[lang] for lang in languages if lang in DEDICATED_MODELS]
    return groups


def best_readings(per_model: Sequence[Sequence[Reading]]) -> list[Reading]:
    """Every model read the same boxes in the same order; keep the most confident reading of each box."""
    return [max(candidates, key=lambda r: r[2]) for candidates in zip(*per_model)]


class TextReader:
    """Loads the OCR models on first use, so the server starts quickly.

    Text is located once, then every recognizer reads the same boxes and the most
    confident reading wins: Arabic signs go to the Arabic model, English to the English one.
    """

    def __init__(
        self,
        languages: Sequence[str] = ("ar", "en"),
        use_gpu: bool = True,
        model_dir: Path | None = None,
        min_confidence: float = 0.3,
    ) -> None:
        self.languages = list(languages)
        self.use_gpu = use_gpu
        self.model_dir = model_dir
        self.min_confidence = min_confidence
        self._readers = []
        # One reading at a time: the frame thread checks for cards and IDs while the analyzer reads signs
        self._lock = threading.RLock()
        self._remembered: tuple[np.ndarray, list[TextItem]] | None = None

    def load(self) -> None:
        with self._lock:
            self._load()

    def _load(self) -> None:
        if self._readers:
            return
        import easyocr  # Heavy import (PyTorch), only when OCR is actually used

        if self.model_dir:
            self.model_dir.mkdir(parents=True, exist_ok=True)
        self._readers = [
            easyocr.Reader(
                group,
                gpu=self.use_gpu,
                model_storage_directory=str(self.model_dir) if self.model_dir else None,
                detector=i == 0,  # Only the first model locates text
                verbose=False,
            )
            for i, group in enumerate(recognizer_groups(self.languages))
        ]
        log.info("OCR ready: models=%s gpu=%s", recognizer_groups(self.languages), self.use_gpu)

    def read(self, image: np.ndarray) -> list[TextItem]:
        with self._lock:
            if self._remembered and self._remembered[0] is image:  # Already read before it was stored
                return self._remembered[1]
            return self._read(image)

    def remember(self, image: np.ndarray, items: list[TextItem]) -> None:
        """The text of this exact image (the same object, as stored), so reading it again costs nothing."""
        with self._lock:
            self._remembered = (image, items)

    def _read(self, image: np.ndarray) -> list[TextItem]:
        self._load()
        from easyocr.utils import reformat_input

        rgb, gray = reformat_input(image)
        horizontal, free = self._readers[0].detect(rgb, reformat=False)
        boxes = horizontal[0], free[0]
        per_model = [reader.recognize(gray, *boxes, reformat=False) for reader in self._readers]
        items = []
        for points, text, confidence in best_readings(per_model):
            text = text.strip()
            if len(text) < 2 or confidence < self.min_confidence:
                continue
            items.append(TextItem(text, round(float(confidence), 3), quad_to_box(points), detect_language(text)))
        return items
