"""Proactive warnings (bonus): speaks up, unasked, when something large is right in the user's way.

Every analyzed frame is checked for obstacles that YOLO found big (so probably close). A warning is
given in all three languages; the phone speaks the one of its last answer. It only ever warns: it
never says the way is clear or safe.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass

from app.vision.results import FrameAnalysis

MIN_AREA = 0.12  # Box covers this much of the frame: close enough to matter
MIN_CONFIDENCE = 0.5
MAX_AGE_S = 3.0  # Frames that waited longer in the analysis queue are no longer "now"
REPEAT_AFTER_S = 8.0  # The same obstacle in the same place is announced again only after this

NAMES = {
    "person": {"en": "a person", "fr": "une personne", "ar": "شخص"},
    "bicycle": {"en": "a bicycle", "fr": "un vélo", "ar": "دراجة"},
    "motorcycle": {"en": "a motorcycle", "fr": "une moto", "ar": "دراجة نارية"},
    "car": {"en": "a car", "fr": "une voiture", "ar": "سيارة"},
    "bus": {"en": "a bus", "fr": "un bus", "ar": "حافلة"},
    "truck": {"en": "a truck", "fr": "un camion", "ar": "شاحنة"},
    "dog": {"en": "a dog", "fr": "un chien", "ar": "كلب"},
    "chair": {"en": "a chair", "fr": "une chaise", "ar": "كرسي"},
    "bench": {"en": "a bench", "fr": "un banc", "ar": "مقعد"},
    "dining table": {"en": "a table", "fr": "une table", "ar": "طاولة"},
    "fire hydrant": {"en": "a fire hydrant", "fr": "une borne d'incendie", "ar": "صنبور إطفاء"},
}
WHERE = {
    "center": {"en": "ahead", "fr": "devant vous", "ar": "أمامك"},
    "left": {"en": "on your left", "fr": "à votre gauche", "ar": "على يسارك"},
    "right": {"en": "on your right", "fr": "à votre droite", "ar": "على يمينك"},
}
TEMPLATE = {"en": "Careful: {name} {where}.", "fr": "Attention : {name} {where}.", "ar": "انتبه: {name} {where}."}


@dataclass(frozen=True)
class ObstacleWarning:
    id: int
    at: float
    frame_id: int
    label: str
    position: str
    text: dict[str, str]  # Language -> what to say


def warning_text(label: str, position: str) -> dict[str, str]:
    return {
        lang: TEMPLATE[lang].format(name=NAMES[label][lang], where=WHERE[position][lang]) for lang in TEMPLATE
    }


class Warnings:
    def __init__(self, clock: Callable[[], float] = time.time, keep: int = 50) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._recent: deque[ObstacleWarning] = deque(maxlen=keep)
        self._last_said: dict[tuple[str, str], float] = {}
        self._next_id = 1

    def check(self, frame, analysis: FrameAnalysis) -> list[ObstacleWarning]:
        """Called with every analyzed frame. Returns the new warnings, if any."""
        now = self._clock()
        if now - frame.timestamp > MAX_AGE_S:
            return []
        close = [
            o
            for o in analysis.objects
            if o.label in NAMES and o.area >= MIN_AREA and o.confidence >= MIN_CONFIDENCE
        ]
        new = []
        with self._lock:
            # Biggest first: the closest obstacle is announced first
            for obj in sorted(close, key=lambda o: o.area, reverse=True):
                key = (obj.label, obj.position)
                if now - self._last_said.get(key, float("-inf")) < REPEAT_AFTER_S:
                    continue
                self._last_said[key] = now
                warning = ObstacleWarning(
                    self._next_id, now, frame.id, obj.label, obj.position, warning_text(obj.label, obj.position)
                )
                self._next_id += 1
                self._recent.append(warning)
                new.append(warning)
        return new

    def since(self, after: int | None) -> dict:
        """Warnings newer than `after`. Without `after`, only the latest id, so a phone that just
        connected doesn't read out old warnings."""
        with self._lock:
            last_id = self._next_id - 1
            items = [] if after is None else [asdict(w) for w in self._recent if w.id > after]
        return {"last_id": last_id, "warnings": items}
