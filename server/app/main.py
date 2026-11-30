import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.assistant.assistant import Assistant
from app.assistant.routes import router as assistant_router
from app.assistant.voice import Voice
from app.assistant.warnings import Warnings
from app.config import STORAGE_DIR, WEIGHTS_DIR, settings
from app.db.memory import MemoryFrameStore
from app.db.records import FrameRepository
from app.db.retention import RetentionJob
from app.frames.pipeline import FrameProcessor
from app.frames.privacy import CardFinder, FaceBlurrer, SensitiveTextBlurrer
from app.frames.routes import router as frames_router
from app.stream.reader import StreamReader
from app.stream.routes import router as stream_router
from app.vision.analyzer import FrameAnalyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


def build_store() -> FrameRepository:
    if not settings.database_url:
        log.warning("DATABASE_URL is not set: frames are kept in memory only and lost on restart")
        return MemoryFrameStore(settings.frame_buffer_size)
    from app.db.images import ImageFiles
    from app.db.postgres import PostgresFrameStore

    return PostgresFrameStore(settings.database_url, ImageFiles(STORAGE_DIR / "frames"))


def build_assistant(store: FrameRepository, analyzer: FrameAnalyzer | None, processor: FrameProcessor) -> Assistant:
    from app.assistant.llm import ClaudeModel, GeminiModel
    from app.assistant.speech import SpeechToText

    if settings.vlm_provider == "claude":
        model = ClaudeModel(settings.vlm_api_key, settings.vlm_model, settings.vlm_effort)
        key_name = "VLM_API_KEY"
    else:
        model = GeminiModel(settings.gemini_api_key, settings.gemini_model)
        key_name = "GEMINI_API_KEY"
    if not model.configured:
        log.warning("No API key for %s (%s in .env): questions can't be answered until one is added", model.model, key_name)
    speech = SpeechToText(settings.whisper_model, settings.whisper_device, model_dir=WEIGHTS_DIR / "whisper")

    def embedder():
        return analyzer.embedder if analyzer and analyzer.embedder_ready else None

    return Assistant(
        store, model, speech, embedder, max_frames=settings.assistant_max_frames, live_view=processor.live_view
    )


def load_voice(voice: Voice) -> None:
    try:
        voice.load()
    except Exception:  # The phone falls back to its own voices
        log.exception("Could not load the Supertonic voice")


def create_app(
    reader: StreamReader | None = None,
    analyzer: FrameAnalyzer | None = None,
    store: FrameRepository | None = None,
    retention: RetentionJob | None = None,
    assistant: Assistant | None = None,
    voice: Voice | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own reader, analyzer, store and assistant; normally they come from settings."""
    reader = reader or StreamReader(settings.rtsp_url, reconnect_delay=settings.stream_reconnect_delay)
    if store is None:
        store = build_store()
    if analyzer is None and settings.vision_enabled:
        from app.vision.factory import build_analyzer  # Imports PyTorch

        analyzer = build_analyzer(store, settings)
    retention = retention or RetentionJob(
        store, settings.frame_retention_minutes, interval_seconds=settings.retention_check_seconds
    )
    warnings = Warnings(fov_degrees=settings.camera_fov_degrees)
    processor = FrameProcessor(
        reader,
        store,
        sample_fps=settings.frame_sample_fps,
        on_kept=analyzer.submit if analyzer else None,
        blur_faces=FaceBlurrer(WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx") if settings.blur_faces else None,
        blur_sensitive=SensitiveTextBlurrer(
            analyzer.text_reader,
            CardFinder(lambda: analyzer.embedder if analyzer.embedder_ready else None),
            on_found=warnings.card_seen,
        ) if settings.blur_sensitive and analyzer else None,
    )
    if settings.blur_sensitive and not analyzer:
        log.warning("Cards and IDs can't be blurred without OCR (VISION_ENABLED=false)")
    if assistant is None and settings.assistant_enabled:
        assistant = build_assistant(store, analyzer, processor)
    if voice is None and settings.server_voice:
        voice = Voice(WEIGHTS_DIR / "supertonic", settings.voice_name)
    if analyzer:
        analyzer.on_analyzed = warnings.check

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store.open()
        retention.start()
        reader.start()
        processor.start()
        if analyzer:
            analyzer.start()
        if assistant:

            def vision_loaded() -> bool:
                stats = analyzer.stats() if analyzer else None
                return stats is None or stats["ready"] or stats["error"] is not None

            threading.Thread(target=assistant.warm_up, args=(vision_loaded,), name="speech-loader", daemon=True).start()
        if voice:
            threading.Thread(target=load_voice, args=(voice,), name="voice-loader", daemon=True).start()
        yield
        if analyzer:
            analyzer.stop()
        processor.stop()
        reader.stop()
        retention.stop()
        store.close()

    app = FastAPI(title="Basira server", lifespan=lifespan)
    app.state.reader = reader
    app.state.processor = processor
    app.state.analyzer = analyzer
    app.state.retention = retention
    app.state.assistant = assistant
    app.state.warnings = warnings
    app.state.voice = voice
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Frame-Timestamp"],
    )
    app.include_router(stream_router)
    app.include_router(frames_router)
    app.include_router(assistant_router)
    # Logo and shared styles (design tokens from the Figma file)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/health", tags=["health"])
    def health() -> dict:
        return {"status": "ok"}

    return app


app = create_app()
