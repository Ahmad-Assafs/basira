"""Decides which frames are worth keeping: sharp, new and informative."""

from dataclasses import dataclass
from enum import StrEnum

from app.frames.quality import FrameMetrics, hamming


class Reason(StrEnum):
    KEPT_NEW = "kept_new"  # Scene changed since the last kept frame
    KEPT_REFRESH = "kept_refresh"  # Same scene, but nothing kept for a while
    TOO_DARK = "too_dark"
    BLURRY = "blurry"
    UNINFORMATIVE = "uninformative"  # Blank wall, floor, covered lens
    DUPLICATE = "duplicate"


@dataclass(frozen=True)
class SelectionConfig:
    min_brightness: float = 20.0  # Darker than this can't be recovered by enhancement
    min_sharpness: float = 60.0
    # Covered lens or blank wall: ~0. Real rooms: ~0.09. A short sign on a plain wall: ~0.008
    min_edge_density: float = 0.005
    min_hash_distance: int = 10  # Bits (of 64) that must differ from the last kept frame
    max_keep_interval: float = 10.0  # Seconds: keep a frame at least this often, even if the scene is unchanged


@dataclass(frozen=True)
class Decision:
    keep: bool
    reason: Reason


class FrameSelector:
    """Stateful: remembers the last kept frame to judge novelty."""

    def __init__(self, config: SelectionConfig | None = None) -> None:
        self.config = config or SelectionConfig()
        self._last_hash: int | None = None
        self._last_kept_at: float | None = None

    def is_too_dark(self, metrics: FrameMetrics) -> bool:
        return metrics.brightness < self.config.min_brightness

    def evaluate(self, metrics: FrameMetrics, timestamp: float) -> Decision:
        """Judges a frame. `metrics` should be measured after lighting correction."""
        c = self.config
        if self.is_too_dark(metrics):
            return Decision(False, Reason.TOO_DARK)
        if metrics.sharpness < c.min_sharpness:
            return Decision(False, Reason.BLURRY)
        if metrics.edge_density < c.min_edge_density:
            return Decision(False, Reason.UNINFORMATIVE)

        if self._last_hash is None or hamming(metrics.dhash, self._last_hash) >= c.min_hash_distance:
            reason = Reason.KEPT_NEW
        elif timestamp - self._last_kept_at >= c.max_keep_interval:
            reason = Reason.KEPT_REFRESH
        else:
            return Decision(False, Reason.DUPLICATE)

        self._last_hash = metrics.dhash
        self._last_kept_at = timestamp
        return Decision(True, reason)
