"""Answers a question about what the camera saw: speech -> plan -> retrieve frames -> answer -> safety rules.

1. Speech to text (Whisper), if the question was spoken.
2. Claude turns the question into a search plan: an English scene description for CLIP,
   written words to look for, an object label, a time window, and whether it is about "now".
3. Retrieval combines the newest frames, text matches, object matches and CLIP matches.
4. Claude answers from those frames, in the question's language, as structured JSON.
5. safety.py enforces the hard rules: never "safe", and "I'm not sure" when evidence is weak.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.assistant.llm import DraftAnswer, Evidence, ModelRefused, SearchPlan
from app.assistant.safety import (
    CAMERA_OFF,
    NOT_SURE,
    NOTHING_SEEN,
    SERVICE_DOWN,
    TOO_DARK,
    apply_rules,
    normalize_language,
)
from app.assistant.speech import Transcript
from app.db.records import FrameQuery, FrameRepository, KeptFrame, QARecord

log = logging.getLogger(__name__)

# CLIP text-to-image similarity below this is not a real match (matches measured 0.22-0.32, misses <= 0.17)
MIN_SIMILARITY = 0.2
NEWEST_FRAMES = 2  # Frames given for "what is in front of me" questions
# Live views (FrameProcessor.live_view) that can't answer "what is in front of me": (message, rule recorded)
UNUSABLE_VIEW = {"dark": (TOO_DARK, "too_dark"), "offline": (CAMERA_OFF, "camera_off")}


class LanguageModelLike(Protocol):
    def plan(self, question: str) -> SearchPlan: ...
    def answer(self, question: str, language: str, evidence: list[Evidence]) -> DraftAnswer: ...


class SpeechLike(Protocol):
    def transcribe(self, audio: bytes) -> Transcript: ...


class TextEmbedderLike(Protocol):
    def embed_text(self, text: str) -> np.ndarray: ...


class AssistantUnavailable(RuntimeError):
    pass


@dataclass
class Timer:
    timings: dict[str, float] = field(default_factory=dict)

    def measure(self, name: str, started: float) -> None:
        self.timings[f"{name}_ms"] = round((time.perf_counter() - started) * 1000, 1)


def size_word(area: float) -> str:
    """Box size as a rough distance cue."""
    if area > 0.25:
        return "large, close"
    if area > 0.05:
        return "medium"
    return "small, far"


class Assistant:
    def __init__(
        self,
        store: FrameRepository,
        model: LanguageModelLike,
        speech: SpeechLike | None = None,
        embedder: Callable[[], TextEmbedderLike | None] = lambda: None,
        max_frames: int = 4,
        clock: Callable[[], float] = time.time,
        live_view: Callable[[], str] = lambda: "ok",
    ) -> None:
        self._store = store
        self._live_view = live_view  # "ok", "dark" or "offline" (FrameProcessor.live_view)
        self._model = model
        self._speech = speech
        self._embedder = embedder  # A getter: CLIP may still be loading
        self.max_frames = max_frames
        self._clock = clock

    @property
    def configured(self) -> bool:
        """False when the answer model has no API key."""
        return getattr(self._model, "configured", True)

    def status(self) -> dict:
        return {
            "enabled": True,
            "model": getattr(self._model, "model", None),
            "configured": self.configured,
            "speech": {
                "enabled": self._speech is not None,
                "ready": getattr(self._speech, "ready", self._speech is not None),
                "model": getattr(self._speech, "model_size", None),
                "device": getattr(self._speech, "device", None),
            },
            "search_by_meaning": self._embedder() is not None,
            "live_view": self._live_view(),
        }

    def warm_up(self, wait_until: Callable[[], bool], timeout: float = 600) -> None:
        """Loads Whisper once `wait_until()` is true (after the vision models: parallel model imports can deadlock)."""
        deadline = time.time() + timeout
        while not wait_until() and time.time() < deadline:
            time.sleep(0.5)
        load = getattr(self._speech, "load", None)
        if load:
            try:
                load()
            except Exception:
                log.exception("Could not load speech to text; spoken questions will fail")

    def ask_voice(self, audio: bytes) -> QARecord:
        if self._speech is None:
            raise AssistantUnavailable("speech to text is off")
        started = time.perf_counter()
        transcript = self._speech.transcribe(audio)
        stt_ms = round((time.perf_counter() - started) * 1000, 1)
        return self.ask(transcript.text, source="voice", language_hint=transcript.language, extra_timings={"stt_ms": stt_ms})

    def ask(
        self, question: str, source: str = "text", language_hint: str | None = None, extra_timings: dict | None = None
    ) -> QARecord:
        asked_at = self._clock()
        timer = Timer(dict(extra_timings or {}))
        # The total includes work done before this call (speech to text)
        total_started = time.perf_counter() - sum(timer.timings.values()) / 1000
        question = question.strip()
        hint = normalize_language(language_hint)
        if not question:
            return self._save(asked_at, question, hint, NOT_SURE[hint], "low", [], None, ["not_sure"], timer, source)

        started = time.perf_counter()
        plan = self._plan(question, hint)
        timer.measure("plan", started)
        # Whisper hears the language; Claude reads it from typed text
        language = normalize_language(language_hint if language_hint in ("en", "fr", "ar") else plan.language)

        # About "now" while the camera shows nothing usable: the stored frames are from before,
        # and describing them as the present would mislead the user
        live = self._live_view()
        if plan.about_now and live in UNUSABLE_VIEW:
            message, rule = UNUSABLE_VIEW[live]
            timer.measure("total", total_started)
            return self._save(asked_at, question, language, message[language], "low", [], plan, [rule], timer, source)

        started = time.perf_counter()
        evidence = self.retrieve(plan)
        timer.measure("retrieve", started)
        if not evidence:
            timer.measure("total", total_started)
            return self._save(asked_at, question, language, NOTHING_SEEN[language], "low", [], plan, ["not_sure"], timer, source)

        started = time.perf_counter()
        draft, service_error = self._answer(question, language, evidence)
        timer.measure("answer", started)

        answer, rules = apply_rules(draft.answer, language, confident=draft.confidence != "low")
        if service_error:
            rules = ["service_error"] + [r for r in rules if r != "not_sure"]
        shown = {e.frame_id for e in evidence}
        frame_ids = [i for i in draft.used_frame_ids if i in shown] or [e.frame_id for e in evidence]
        timer.measure("total", total_started)
        return self._save(asked_at, question, language, answer, draft.confidence, frame_ids, plan, rules, timer, source)

    def _answer(self, question: str, language: str, evidence: list[Evidence]) -> tuple[DraftAnswer, bool]:
        """Asks the model; on a failure (e.g. an upload timeout on a slow connection) retries once with
        only the best frame, then gives a spoken "I'm not sure" instead of an error. Returns (draft, failed)."""
        attempts = [evidence] if len(evidence) == 1 else [evidence, evidence[:1]]
        for i, frames in enumerate(attempts):
            try:
                return self._model.answer(question, language, frames), False
            except ModelRefused:
                return DraftAnswer(answer=NOT_SURE[language], confidence="low", used_frame_ids=[]), False
            except Exception:
                log.exception("Answering failed (attempt %d of %d, %d frames)", i + 1, len(attempts), len(frames))
        return DraftAnswer(answer=SERVICE_DOWN[language], confidence="low", used_frame_ids=[]), True

    def _plan(self, question: str, hint: str) -> SearchPlan:
        try:
            return self._model.plan(question)
        except Exception:
            log.exception("Planning the search failed; falling back to the newest frames")
            return SearchPlan(
                language=hint, scene_query=question, text_query=None, object_label=None, minutes_ago=None, about_now=True
            )

    def retrieve(self, plan: SearchPlan) -> list[Evidence]:
        """Frames for the question, best first: text matches, the newest frames (if it's about now),
        CLIP matches, object matches; the newest frames when nothing matched."""
        now = self._clock()
        start = now - plan.minutes_ago * 60 if plan.minutes_ago else None
        found: dict[int, tuple[KeptFrame, list[str]]] = {}

        def add(frames: list[KeptFrame], reason: str) -> None:
            for frame in frames:
                found.setdefault(frame.id, (frame, []))[1].append(reason)

        if plan.text_query:
            add(self._store.search(FrameQuery(text=plan.text_query, start=start, limit=3)), "text")
        if plan.about_now:
            add(self._store.search(FrameQuery(limit=NEWEST_FRAMES)), "now")
        embedder = self._embedder()
        if embedder is not None and plan.scene_query:
            similar = self._store.search_similar(embedder.embed_text(plan.scene_query), FrameQuery(start=start, limit=3))
            add([s.frame for s in similar if s.similarity >= MIN_SIMILARITY], "meaning")
        if plan.object_label:
            add(self._store.search(FrameQuery(object=plan.object_label, start=start, limit=2)), "object")
        if not found:  # Nothing matched: answer from what is in front of the user now
            add(self._store.search(FrameQuery(limit=NEWEST_FRAMES)), "now")

        evidence = []
        for frame, reasons in list(found.values())[: self.max_frames]:
            image = self._store.image(frame.id)
            if image is None:  # Deleted as too old in the meantime
                continue
            analysis = frame.analysis
            evidence.append(
                Evidence(
                    frame_id=frame.id,
                    image=image,
                    age_seconds=max(0.0, now - frame.timestamp),
                    texts=[t.text for t in analysis.texts] if analysis else [],
                    objects=[f"{o.label} ({o.position}, {size_word(o.area)})" for o in analysis.objects] if analysis else [],
                    matched_by=reasons,
                )
            )
        return evidence

    def _save(self, asked_at, question, language, answer, confidence, frame_ids, plan, rules, timer, source) -> QARecord:
        record = QARecord(
            id=0,
            asked_at=asked_at,
            question=question,
            language=language,
            answer=answer,
            confidence=confidence,
            frame_ids=tuple(frame_ids),
            plan=plan.model_dump() if plan else None,
            rules_applied=tuple(rules),
            timings=timer.timings,
            source=source,
        )
        return self._store.add_qa(record)
