"""What is stored about each kept frame, and how stored frames are searched.

Two stores implement FrameRepository: MemoryFrameStore (tests, or running
without Docker) and PostgresFrameStore (the multimedia database).
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.frames.quality import FrameMetrics
from app.frames.selector import Reason
from app.vision.results import FrameAnalysis


@dataclass(frozen=True)
class KeptFrame:
    id: int
    timestamp: float  # When the frame was received from the stream (Unix time)
    image: np.ndarray | None  # Enhanced image; None when listed from the database (use FrameRepository.image)
    metrics: FrameMetrics  # Measured after lighting correction
    reason: Reason
    enhancements: tuple[str, ...]
    analysis: FrameAnalysis | None = None  # OCR text and objects, filled in by the analyzer


@dataclass(frozen=True)
class FrameQuery:
    """All filters are optional and combined with AND. Results are newest first."""

    start: float | None = None  # Unix time, inclusive
    end: float | None = None  # Unix time, exclusive
    text: str | None = None  # OCR text containing this (Postgres also accepts near misses like OCR typos)
    object: str | None = None  # Detected object label, e.g. "person"
    limit: int = 50


class FrameRepository(Protocol):
    def open(self) -> None: ...
    def close(self) -> None: ...
    def add(
        self, timestamp: float, image: np.ndarray, metrics: FrameMetrics, reason: Reason, enhancements: list[str]
    ) -> KeptFrame: ...
    def set_analysis(self, frame_id: int, analysis: FrameAnalysis) -> None: ...
    def search(self, query: FrameQuery) -> list[KeptFrame]: ...
    def get(self, frame_id: int) -> KeptFrame | None: ...
    def image(self, frame_id: int) -> np.ndarray | None: ...
    def delete_before(self, timestamp: float) -> int: ...
    def count(self) -> int: ...
