import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from app.assistant.assistant import Assistant, AssistantUnavailable
from app.db.records import QARecord

log = logging.getLogger(__name__)
router = APIRouter(prefix="/ask", tags=["assistant"])

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # About 10 minutes of compressed speech
TEST_PAGE = Path(__file__).parent / "static" / "ask.html"


class TextQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def get_assistant(request: Request) -> Assistant:
    assistant = request.app.state.assistant
    if assistant is None:
        raise HTTPException(status_code=503, detail="The assistant is off (ASSISTANT_ENABLED=false)")
    if not assistant.configured:
        raise HTTPException(
            status_code=503,
            detail="No API key for the answer model: add GEMINI_API_KEY (or VLM_API_KEY with VLM_PROVIDER=claude) "
            "to the repo-root .env, then restart the server",
        )
    return assistant


def qa_summary(record: QARecord) -> dict:
    return asdict(record) | {
        "asked_at": datetime.fromtimestamp(record.asked_at).astimezone().isoformat(timespec="seconds"),
        "frames": [{"id": i, "image_url": f"/frames/{i}.jpg"} for i in record.frame_ids],
    }


def answer_or_502(call, *args) -> dict:
    try:
        return qa_summary(call(*args))
    except AssistantUnavailable as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("")
def ask_text(request: Request, body: TextQuestion) -> dict:
    """Ask a typed question. The answer is what the phone should speak, in the question's language."""
    return answer_or_502(get_assistant(request).ask, body.question)


@router.post("/voice", openapi_extra={"requestBody": {"content": {"audio/*": {"schema": {"type": "string", "format": "binary"}}}}})
async def ask_voice(request: Request) -> dict:
    """Ask a spoken question: send the recording as the request body (webm, ogg, m4a, wav, mp3...)."""
    assistant = get_assistant(request)
    audio = await request.body()
    if not audio:
        raise HTTPException(status_code=400, detail="Send the recorded question as the request body")
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Recording too long")
    return await run_in_threadpool(answer_or_502, assistant.ask_voice, audio)


@router.get("/history")
def history(request: Request, limit: int = Query(20, ge=1, le=200)) -> list[dict]:
    """Questions and answers, newest first."""
    return [qa_summary(r) for r in request.app.state.processor.store.recent_qa(limit)]


@router.get("/status")
def status(request: Request) -> dict:
    assistant, voice = request.app.state.assistant, request.app.state.voice
    return (assistant.status() if assistant else {"enabled": False}) | {"voice_ready": bool(voice and voice.ready)}


@router.get("/warnings")
def warnings(request: Request, after: int | None = Query(None, ge=0)) -> dict:
    """Proactive obstacle warnings newer than `after` (each in en/fr/ar). Without `after`: just the latest id."""
    return request.app.state.warnings.since(after)


@router.get("/speech", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
def speech(
    request: Request,
    text: str = Query(min_length=1, max_length=1000),
    lang: str = Query("en", pattern="^(en|fr|ar)$"),
) -> Response:
    """The text spoken by the server's voice (Supertonic 3), as a WAV file. 503: use the phone's voice."""
    voice = request.app.state.voice
    if voice is None:
        raise HTTPException(status_code=503, detail="The server voice is off (SERVER_VOICE=false)")
    try:
        return Response(voice.wav(text, lang), media_type="audio/wav")
    except Exception as exc:
        log.exception("Speaking failed")
        raise HTTPException(status_code=503, detail="The server voice is not available") from exc


@router.get("/test", response_class=HTMLResponse, include_in_schema=False)
def test_page() -> str:
    """A page to ask questions by voice or text from the laptop's browser and hear the answer."""
    return TEST_PAGE.read_text(encoding="utf-8")
