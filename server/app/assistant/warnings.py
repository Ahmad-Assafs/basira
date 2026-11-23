"""Proactive warnings (bonus): speaks up, unasked, when something large is right in the user's way.

Every analyzed frame is checked for obstacles that YOLO found big (so probably close). A warning is
given in all three languages; the phone speaks the one of its last answer. It only ever warns: it
never says the way is clear or safe.
"""

import math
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

# Typical real heights in metres, for a rough distance from how tall the box is (pinhole camera)
HEIGHT_M = {
    "person": 1.7, "bicycle": 1.0, "motorcycle": 1.1, "car": 1.5, "bus": 3.0, "truck": 3.0,
    "dog": 0.5, "chair": 0.9, "bench": 0.8, "dining table": 0.75, "fire hydrant": 0.7,
}
EDGE_PX = 3  # A box this close to the top or bottom is cut off: its height says nothing about distance
DISTANCE = {
    "en": ("less than a metre away", "about {d} metres away"),
    "fr": ("à moins d'un mètre", "à environ {d} mètres"),
    "ar": ("على بعد أقل من متر", "على بعد حوالي {d} متر"),
}


def estimate_distance(label: str, box: tuple[int, int, int, int], width: int, height: int, fov_degrees: float) -> float | None:
    """Rough distance in metres, or None when the box is cut off by the frame. fov_degrees is the
    camera's field of view along the frame's long side."""
    top, bottom = box[1], box[3]
    if top <= EDGE_PX or bottom >= height - EDGE_PX or bottom <= top:
        return None
    focal_px = max(width, height) / 2 / math.tan(math.radians(fov_degrees) / 2)
    return HEIGHT_M[label] * focal_px / (bottom - top)


@dataclass(frozen=True)
class ObstacleWarning:
    id: int
    at: float
    frame_id: int
    label: str
    position: str
    distance_m: float | None  # Rough; None when the obstacle is cut off by the frame
    text: dict[str, str]  # Language -> what to say


def warning_text(label: str, position: str, distance_m: float | None = None) -> dict[str, str]:
    text = {}
    for lang in TEMPLATE:
        where = WHERE[position][lang]
        if distance_m is not None:
            near, about = DISTANCE[lang]
            # Half metres; French writes 1,5
            d = f"{round(distance_m * 2) / 2:g}".replace(".", "," if lang == "fr" else ".")
            where += ("، " if lang == "ar" else ", ") + (near if distance_m < 1 else about.format(d=d))
        text[lang] = TEMPLATE[lang].format(name=NAMES[label][lang], where=where)
    return text


class Warnings:
    def __init__(self, clock: Callable[[], float] = time.time, keep: int = 50, fov_degrees: float = 66.0) -> None:
        self._clock = clock
        self._fov = fov_degrees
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
        height, width = frame.image.shape[:2]
        new = []
        with self._lock:
            # Biggest first: the closest obstacle is announced first
            for obj in sorted(close, key=lambda o: o.area, reverse=True):
                key = (obj.label, obj.position)
                if now - self._last_said.get(key, float("-inf")) < REPEAT_AFTER_S:
                    continue
                self._last_said[key] = now
                distance = estimate_distance(obj.label, obj.box, width, height, self._fov)
                warning = ObstacleWarning(
                    self._next_id, now, frame.id, obj.label, obj.position, distance,
                    warning_text(obj.label, obj.position, distance),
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
