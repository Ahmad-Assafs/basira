import threading
from collections import deque
from dataclasses import replace

import numpy as np

from app.db.records import FrameQuery, KeptFrame, QARecord, SimilarFrame
from app.frames.quality import FrameMetrics
from app.frames.selector import Reason
from app.vision.results import FrameAnalysis


def matches(frame: KeptFrame, query: FrameQuery) -> bool:
    if query.start is not None and frame.timestamp < query.start:
        return False
    if query.end is not None and frame.timestamp >= query.end:
        return False
    if query.text:
        texts = frame.analysis.texts if frame.analysis else ()
        if not any(query.text.casefold() in t.text.casefold() for t in texts):
            return False
    if query.object:
        objects = frame.analysis.objects if frame.analysis else ()
        if not any(o.label.casefold() == query.object.casefold() for o in objects):
            return False
    return True


class MemoryFrameStore:
    """Thread-safe ring buffer of the most recent kept frames. Nothing survives a restart."""

    def __init__(self, capacity: int) -> None:
        self._frames: deque[KeptFrame] = deque(maxlen=capacity)
        self._embeddings: dict[int, np.ndarray] = {}
        self._qa: list[QARecord] = []
        self._lock = threading.Lock()
        self._next_id = 1

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def add(
        self, timestamp: float, image: np.ndarray, metrics: FrameMetrics, reason: Reason, enhancements: list[str]
    ) -> KeptFrame:
        with self._lock:
            frame = KeptFrame(self._next_id, timestamp, image, metrics, reason, tuple(enhancements))
            self._next_id += 1
            self._frames.append(frame)
            return frame

    def set_analysis(self, frame_id: int, analysis: FrameAnalysis) -> None:
        """Attaches OCR/object results. Does nothing if the frame has already left the buffer."""
        with self._lock:
            for i, frame in enumerate(self._frames):
                if frame.id == frame_id:
                    self._frames[i] = replace(frame, analysis=analysis)
                    return

    def set_embedding(self, frame_id: int, embedding: np.ndarray) -> None:
        with self._lock:
            if any(f.id == frame_id for f in self._frames):
                self._embeddings[frame_id] = embedding

    def search(self, query: FrameQuery) -> list[KeptFrame]:
        with self._lock:
            frames = sorted(self._frames, key=lambda f: f.timestamp, reverse=True)
        return [f for f in frames if matches(f, query)][: query.limit]

    def search_similar(self, embedding: np.ndarray, query: FrameQuery) -> list[SimilarFrame]:
        with self._lock:
            candidates = [(f, self._embeddings.get(f.id)) for f in self._frames]
        scored = [
            SimilarFrame(f, float(np.dot(e, embedding)))  # Both normalized: dot product = cosine
            for f, e in candidates
            if e is not None and matches(f, query)
        ]
        return sorted(scored, key=lambda s: s.similarity, reverse=True)[: query.limit]

    def get(self, frame_id: int) -> KeptFrame | None:
        with self._lock:
            return next((f for f in self._frames if f.id == frame_id), None)

    def image(self, frame_id: int) -> np.ndarray | None:
        frame = self.get(frame_id)
        return frame.image if frame else None

    def delete_before(self, timestamp: float) -> int:
        with self._lock:
            kept = [f for f in self._frames if f.timestamp >= timestamp]
            deleted = len(self._frames) - len(kept)
            self._frames = deque(kept, maxlen=self._frames.maxlen)
            ids = {f.id for f in kept}
            self._embeddings = {i: e for i, e in self._embeddings.items() if i in ids}
            return deleted

    def count(self) -> int:
        with self._lock:
            return len(self._frames)

    def add_qa(self, record: QARecord) -> QARecord:
        with self._lock:
            stored = replace(record, id=len(self._qa) + 1)
            self._qa.append(stored)
            return stored

    def recent_qa(self, limit: int) -> list[QARecord]:
        with self._lock:
            return list(reversed(self._qa))[:limit]
