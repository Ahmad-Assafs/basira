"""Samples the live stream, keeps the useful frames and enhances them.

Kept frames are saved to the frame store (the database, or memory in tests),
then OCR text and detected objects are added by the analyzer.
"""

import logging
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from app.db.records import FrameRepository, KeptFrame
from app.frames.enhance import EnhanceConfig, correct_lighting, needs_lighting_fix, sharpen_if_soft
from app.frames.quality import FrameMetrics, measure
from app.frames.selector import Decision, FrameSelector, Reason
from app.stream.reader import StreamReader

log = logging.getLogger(__name__)

# What the camera sees right now is judged on the frames evaluated in this many seconds
LIVE_WINDOW_S = 3.0


class LiveView:
    OK = "ok"  # Frames are arriving and usable
    DARK = "dark"  # Frames are arriving, but most are too dark to see anything
    OFFLINE = "offline"  # No frames: the phone isn't streaming


def process_frame(
    image: np.ndarray, timestamp: float, selector: FrameSelector, enhance_config: EnhanceConfig
) -> tuple[Decision, np.ndarray, FrameMetrics, list[str]]:
    """Measures, lighting-corrects, judges and (if kept) sharpens one frame."""
    metrics = measure(image)
    if selector.is_too_dark(metrics):
        return Decision(False, Reason.TOO_DARK), image, metrics, []

    steps: list[str] = []
    if needs_lighting_fix(metrics, enhance_config):
        # Judge the corrected frame: a dark frame looks blurry until it is brightened.
        # Keep the original hash: CLAHE adapts per region, so the same scene would hash
        # differently every frame and look "new".
        image, steps = correct_lighting(image, metrics, enhance_config)
        metrics = replace(measure(image), dhash=metrics.dhash)

    decision = selector.evaluate(metrics, timestamp)
    if decision.keep:
        image, sharpen_steps = sharpen_if_soft(image, metrics, enhance_config)
        steps += sharpen_steps
    return decision, image, metrics, steps


class FrameProcessor:
    def __init__(
        self,
        reader: StreamReader,
        store: FrameRepository,
        selector: FrameSelector | None = None,
        enhance_config: EnhanceConfig | None = None,
        sample_fps: float = 2.0,
        on_kept: Callable[[KeptFrame], None] | None = None,
        clock: Callable[[], float] = time.time,
        blur_faces: Callable[[np.ndarray], tuple[np.ndarray, int]] | None = None,
        blur_sensitive: Callable[[np.ndarray], tuple[np.ndarray, int]] | None = None,
    ) -> None:
        self._reader = reader
        self._clock = clock
        self._recent: deque[tuple[float, str]] = deque(maxlen=64)  # (when evaluated, outcome)
        self.store = store
        self._on_kept = on_kept
        self._blur_faces = blur_faces
        self._faces_blurred = 0
        self._blur_sensitive = blur_sensitive
        self._sensitive_blurred = 0
        self._selector = selector or FrameSelector()
        self._enhance_config = enhance_config or EnhanceConfig()
        self.sample_fps = sample_fps
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._outcomes: Counter[str] = Counter()
        self._enhanced = 0
        self._total_ms = 0.0
        self._last_index: int | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="frame-processor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def stats(self) -> dict:
        with self._lock:
            evaluated = sum(self._outcomes.values())
            kept = sum(n for reason, n in self._outcomes.items() if reason.startswith("kept"))
            return {
                "sample_fps": self.sample_fps,
                "evaluated": evaluated,
                "kept": kept,
                "enhanced": self._enhanced,
                "faces_blurred": self._faces_blurred if self._blur_faces else None,
                "sensitive_blurred": self._sensitive_blurred if self._blur_sensitive else None,  # Areas hidden on cards/IDs
                "outcomes": dict(self._outcomes),
                "avg_processing_ms": round(self._total_ms / evaluated, 1) if evaluated else None,
                "stored": self.store.count(),
                "live_view": self._live_view_locked(),
            }

    def live_view(self) -> str:
        """Whether the camera shows something right now. Stored frames can be minutes old (a dark room
        keeps nothing new), so questions about "now" must not be answered from them alone."""
        with self._lock:
            return self._live_view_locked()

    def _live_view_locked(self) -> str:
        since = self._clock() - LIVE_WINDOW_S
        recent = [reason for at, reason in self._recent if at >= since]
        if not recent:
            return LiveView.OFFLINE
        dark = sum(1 for reason in recent if reason == Reason.TOO_DARK)
        return LiveView.DARK if dark * 2 > len(recent) else LiveView.OK

    def step(self) -> KeptFrame | None:
        """Processes the reader's latest frame if it is new. Returns the frame if it was kept."""
        frame = self._reader.latest()
        if frame is None or frame.index == self._last_index:
            return None
        self._last_index = frame.index

        started = time.perf_counter()
        decision, image, metrics, steps = process_frame(frame.image, frame.timestamp, self._selector, self._enhance_config)
        elapsed_ms = (time.perf_counter() - started) * 1000

        keep, faces, sensitive = decision.keep, 0, 0
        if keep:
            try:
                if self._blur_faces:
                    image, faces = self._blur_faces(image)
                if self._blur_sensitive:
                    image, sensitive = self._blur_sensitive(image)
            except Exception:  # Not stored rather than stored with a face or a card number showing
                log.exception("Privacy blurring failed; the frame was not stored")
                keep = False
        kept = self.store.add(frame.timestamp, image, metrics, decision.reason, steps) if keep else None
        with self._lock:
            self._outcomes[decision.reason] += 1
            self._recent.append((self._clock(), decision.reason))
            self._total_ms += elapsed_ms
            if kept and steps:
                self._enhanced += 1
            if kept:
                self._faces_blurred += faces
                self._sensitive_blurred += sensitive
        if kept and self._on_kept:
            self._on_kept(kept)
        return kept

    def _run(self) -> None:
        interval = 1.0 / self.sample_fps
        while not self._stop.wait(interval):
            try:
                self.step()
            except Exception:
                log.exception("Frame processing failed")
