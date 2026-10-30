"""Reads text in frames (signs, labels, door plates) with EasyOCR."""

import logging
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.vision.results import TextItem

log = logging.getLogger(__name__)

ARABIC_CHARS = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")


def detect_language(text: str) -> str:
    return "ar" if ARABIC_CHARS.search(text) else "en"


def quad_to_box(points: Sequence[Sequence[float]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


class TextReader:
    """Loads the OCR model on first use, so the server starts quickly."""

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
        self._reader = None

    def load(self) -> None:
        if self._reader is not None:
            return
        import easyocr  # Heavy import (PyTorch), only when OCR is actually used

        if self.model_dir:
            self.model_dir.mkdir(parents=True, exist_ok=True)
        self._reader = easyocr.Reader(
            self.languages,
            gpu=self.use_gpu,
            model_storage_directory=str(self.model_dir) if self.model_dir else None,
            verbose=False,
        )
        log.info("OCR ready: languages=%s gpu=%s", self.languages, self.use_gpu)

    def read(self, image: np.ndarray) -> list[TextItem]:
        self.load()
        items = []
        for points, text, confidence in self._reader.readtext(image):
            text = text.strip()
            if len(text) < 2 or confidence < self.min_confidence:
                continue
            items.append(TextItem(text, round(float(confidence), 3), quad_to_box(points), detect_language(text)))
        return items
