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
    """All filters are optional and combined with AND. Results are newest first (or most similar first)."""

    start: float | None = None  # Unix time, inclusive
    end: float | None = None  # Unix time, exclusive
    text: str | None = None  # OCR text containing this (Postgres also accepts near misses like OCR typos)
    object: str | None = None  # Detected object label, e.g. "person"
    limit: int = 50


@dataclass(frozen=True)
class SimilarFrame:
    frame: KeptFrame
    similarity: float  # Cosine similarity of the CLIP embeddings, -1 to 1 (text vs image: usually 0.1-0.35)


@dataclass(frozen=True)
class QARecord:
    """One question and its answer, kept for the dashboard's Q&A history."""

    id: int  # 0 until stored
    asked_at: float  # Unix time
    question: str
    language: str  # en, fr or ar
    answer: str  # Exactly what the phone speaks, after the safety rules
    confidence: str  # high, medium or low
    frame_ids: tuple[int, ...]  # Frames the answer is based on
    plan: dict | None  # The search plan the model made
    rules_applied: tuple[str, ...]  # Safety rules that changed the answer: no_safety_claims, not_sure
    timings: dict  # stt_ms, plan_ms, retrieve_ms, answer_ms, total_ms
    source: str  # voice or text


class FrameRepository(Protocol):
    def open(self) -> None: ...
    def close(self) -> None: ...
    def add(
        self, timestamp: float, image: np.ndarray, metrics: FrameMetrics, reason: Reason, enhancements: list[str]
    ) -> KeptFrame: ...
    def set_analysis(self, frame_id: int, analysis: FrameAnalysis) -> None: ...
    def set_embedding(self, frame_id: int, embedding: np.ndarray) -> None: ...
    def search(self, query: FrameQuery) -> list[KeptFrame]: ...
    def search_similar(self, embedding: np.ndarray, query: FrameQuery) -> list[SimilarFrame]: ...
    def get(self, frame_id: int) -> KeptFrame | None: ...
    def image(self, frame_id: int) -> np.ndarray | None: ...
    def delete_before(self, timestamp: float) -> int: ...
    def count(self) -> int: ...
    def add_qa(self, record: QARecord) -> QARecord: ...  # Returns it with its id
    def recent_qa(self, limit: int) -> list[QARecord]: ...  # Newest first
