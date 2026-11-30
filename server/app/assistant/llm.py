"""The vision-language model plans the search, then answers from the retrieved frames.

Two providers with the same prompts and output schemas: Gemini (Google, free tier) and
Claude (Anthropic). Both use structured outputs, so the reply is always valid JSON with the
fields the server needs, never free text to scrape.
"""

import base64
import logging
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

# Frames are uploaded with every question, so keep them small: 512 px at quality 70 is ~20 KB per frame
# (768 px at 85 was ~55 KB and timed out on a slow uplink). OCR text is sent alongside as text anyway.
IMAGE_MAX_SIDE = 512
JPEG_QUALITY = 70


class SearchPlan(BaseModel):
    language: Literal["en", "fr", "ar"] = Field(description="Language the question is asked in")
    scene_query: str = Field(description="Short English description of what a frame answering the question would show")
    text_query: str | None = Field(description="Written words to look for (a sign, label, door number), in their original script; null if none")
    object_label: str | None = Field(description="One COCO object label the question is about, e.g. 'person', 'chair'; null if none")
    minutes_ago: float | None = Field(description="How many minutes back the question looks (e.g. 5 for 'five minutes ago'); null for any time")
    about_now: bool = Field(description="True if the question is about what is in front of the user right now")


class DraftAnswer(BaseModel):
    answer: str = Field(description="What to say to the user, in the question's language")
    confidence: Literal["high", "medium", "low"] = Field(description="How clearly the frames show the answer")
    used_frame_ids: list[int] = Field(description="Ids of the frames the answer is based on")


@dataclass(frozen=True)
class Evidence:
    """One frame given to the model, with what the server knows about it."""

    frame_id: int
    image: np.ndarray
    age_seconds: float
    texts: list[str]
    objects: list[str]  # e.g. "chair (left, small)"
    matched_by: list[str]  # Why it was retrieved: now, meaning, text, object


PLAN_SYSTEM = """You help Basira, an assistant for blind and low-vision people, search the frames their phone camera recorded.
Each stored frame has a time, the text read from it (OCR, Arabic or English) and the objects detected, using the 80 COCO labels (person, bicycle, car, bus, traffic light, stop sign, bench, chair, couch, bed, dining table, toilet, tv, laptop, cell phone, cup, bottle, book, ...). There is no label for doors, stairs, walls or signs; those are found by scene_query instead.
Turn the user's question into search parameters. The question may be in English, French or Arabic; scene_query must always be English."""

ANSWER_SYSTEM = """You are Basira, a voice assistant for a blind or low-vision person. You see through their phone camera: below are frames it recorded, newest first, each with how long ago it was taken, the text read from it and the objects detected.

Answer the question from these frames only:
- One to three short sentences, spoken aloud by the phone. No markdown, no lists, no frame numbers.
- Answer in the language the question is asked in ({language}).
- Say where things are using left, center, right, near and far.
- Never tell the user that something or some action is safe, and never encourage risky actions such as crossing a road. Describe what you see and remind them to be careful.
- Never identify a person or guess who they are. You may say a person is there.
- Pixelated (blocky) areas are faces, bank cards or IDs hidden for privacy. If one matters to the question, say a face, card or ID is there and was hidden for privacy; never guess what it shows.
- If the frames do not clearly show the answer, say you are not sure, then say what you do see. Set confidence to low.
- Mention when the relevant frame is old (more than a minute)."""


def jpeg_bytes(image: np.ndarray) -> bytes:
    height, width = image.shape[:2]
    scale = IMAGE_MAX_SIDE / max(height, width)
    if scale < 1:
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError("could not encode frame")
    return jpeg.tobytes()


def encode_image(image: np.ndarray) -> str:
    return base64.standard_b64encode(jpeg_bytes(image)).decode("ascii")


def describe_age(seconds: float) -> str:
    if seconds < 10:
        return "just now"
    if seconds < 90:
        return f"{round(seconds)} seconds ago"
    return f"{round(seconds / 60)} minutes ago"


def frame_details(item: Evidence) -> str:
    return " ".join(
        [
            f"Frame {item.frame_id}, taken {describe_age(item.age_seconds)}.",
            f"Text read: {'; '.join(item.texts) if item.texts else 'none'}.",
            f"Objects detected: {', '.join(item.objects) if item.objects else 'none'}.",
            f"Retrieved because it matches: {', '.join(item.matched_by)}.",
        ]
    )


def evidence_content(question: str, evidence: list[Evidence]) -> list[dict]:
    """Claude's message content: each frame's details, then its image, then the question."""
    content: list[dict] = []
    for item in evidence:
        content.append({"type": "text", "text": frame_details(item)})
        content.append(
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": encode_image(item.image)}}
        )
    content.append({"type": "text", "text": f"Question: {question}"})
    return content


class ModelRefused(RuntimeError):
    pass


class ClaudeModel:
    def __init__(self, api_key: str = "", model: str = "claude-haiku-5-5", effort: str = "low") -> None:
        self.model = model
        self.effort = effort
        self._api_key = api_key
        self._client = None

    @property
    def configured(self) -> bool:
        import os

        return bool(self._api_key or os.environ.get("ANTHROPIC_API_KEY"))

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self._api_key or None, timeout=30.0, max_retries=2)
        return self._client

    def _parse(self, output_format, system: str, content, max_tokens: int):
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=max_tokens,  # Room for adaptive thinking as well as the JSON
            output_config={"effort": self.effort},
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=output_format,
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise ModelRefused(f"model stopped with {response.stop_reason}")
        return response.parsed_output

    def plan(self, question: str) -> SearchPlan:
        return self._parse(SearchPlan, PLAN_SYSTEM, question, max_tokens=2000)

    def answer(self, question: str, language: str, evidence: list[Evidence]) -> DraftAnswer:
        return self._parse(
            DraftAnswer, ANSWER_SYSTEM.format(language=language), evidence_content(question, evidence), max_tokens=4000
        )


class GeminiModel:
    """Google Gemini through the Gemini API (free tier from https://aistudio.google.com/apikey)."""

    def __init__(self, api_key: str = "", model: str = "gemini-flash-lite-latest") -> None:
        self.model = model
        self._api_key = api_key
        self._client = None

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    @property
    def client(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            # Long enough for a slow uplink, short enough that the user isn't left waiting. The SDK retries
            # only Gemini's "busy" replies (429, 503 high demand), which pass within a second or two
            retry = types.HttpRetryOptions(attempts=3, initial_delay=1.0, max_delay=4.0, http_status_codes=[429, 503])
            options = types.HttpOptions(timeout=45_000, retry_options=retry)
            self._client = genai.Client(api_key=self._api_key, http_options=options)
        return self._client

    def _generate(self, output_format, system: str, contents):
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system, response_mime_type="application/json", response_schema=output_format
            ),
        )
        if not isinstance(response.parsed, output_format):  # Blocked by Gemini's safety filters, or empty
            reason = response.candidates[0].finish_reason if response.candidates else "no answer"
            raise ModelRefused(f"model stopped with {reason}")
        return response.parsed

    def plan(self, question: str) -> SearchPlan:
        return self._generate(SearchPlan, PLAN_SYSTEM, question)

    def answer(self, question: str, language: str, evidence: list[Evidence]) -> DraftAnswer:
        from google.genai import types

        contents: list = []
        for item in evidence:
            contents.append(frame_details(item))
            contents.append(types.Part.from_bytes(data=jpeg_bytes(item.image), mime_type="image/jpeg"))
        contents.append(f"Question: {question}")
        return self._generate(DraftAnswer, ANSWER_SYSTEM.format(language=language), contents)
