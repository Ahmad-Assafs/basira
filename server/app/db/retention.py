"""Deletes stored frames older than the retention window (ground rule: delete old frames)."""

import logging
import threading
import time
from collections.abc import Callable
from typing import Protocol

log = logging.getLogger(__name__)


class DeletableStore(Protocol):
    def delete_before(self, timestamp: float) -> int: ...


class RetentionJob:
    def __init__(
        self,
        store: DeletableStore,
        max_age_minutes: float,
        interval_seconds: float = 60.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self.max_age_minutes = max_age_minutes
        self.interval_seconds = interval_seconds
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._deleted = 0
        self._last_run_at: float | None = None
        self._error: str | None = None

    @property
    def enabled(self) -> bool:
        return self.max_age_minutes > 0

    def start(self) -> None:
        if not self.enabled or (self._thread and self._thread.is_alive()):
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="retention", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def run_once(self) -> int:
        cutoff = self._clock() - self.max_age_minutes * 60
        try:
            deleted = self._store.delete_before(cutoff)
        except Exception as exc:
            log.exception("Deleting old frames failed")
            with self._lock:
                self._error = str(exc)
            return 0
        with self._lock:
            self._deleted += deleted
            self._last_run_at = self._clock()
            self._error = None
        if deleted:
            log.info("Deleted %d frames older than %g minutes", deleted, self.max_age_minutes)
        return deleted

    def stats(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "max_age_minutes": self.max_age_minutes,
                "deleted": self._deleted,
                "last_run_at": self._last_run_at,
                "error": self._error,
            }

    def _run(self) -> None:
        self.run_once()  # Clean up what is left from the last session right away
        while not self._stop.wait(self.interval_seconds):
            self.run_once()
