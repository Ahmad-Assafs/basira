import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import STORAGE_DIR, settings
from app.db.memory import MemoryFrameStore
from app.db.records import FrameRepository
from app.db.retention import RetentionJob
from app.frames.pipeline import FrameProcessor
from app.frames.routes import router as frames_router
from app.stream.reader import StreamReader
from app.stream.routes import router as stream_router
from app.vision.analyzer import FrameAnalyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


def build_store() -> FrameRepository:
    if not settings.database_url:
        log.warning("DATABASE_URL is not set: frames are kept in memory only and lost on restart")
        return MemoryFrameStore(settings.frame_buffer_size)
    from app.db.images import ImageFiles
    from app.db.postgres import PostgresFrameStore

    return PostgresFrameStore(settings.database_url, ImageFiles(STORAGE_DIR / "frames"))


def create_app(
    reader: StreamReader | None = None,
    analyzer: FrameAnalyzer | None = None,
    store: FrameRepository | None = None,
    retention: RetentionJob | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own reader, analyzer and store; normally they come from settings."""
    reader = reader or StreamReader(settings.rtsp_url, reconnect_delay=settings.stream_reconnect_delay)
    if store is None:
        store = build_store()
    if analyzer is None and settings.vision_enabled:
        from app.vision.factory import build_analyzer  # Imports PyTorch

        analyzer = build_analyzer(store, settings)
    retention = retention or RetentionJob(
        store, settings.frame_retention_minutes, interval_seconds=settings.retention_check_seconds
    )
    processor = FrameProcessor(
        reader,
        store,
        sample_fps=settings.frame_sample_fps,
        on_kept=analyzer.submit if analyzer else None,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store.open()
        retention.start()
        reader.start()
        processor.start()
        if analyzer:
            analyzer.start()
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
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Frame-Timestamp"],
    )
    app.include_router(stream_router)
    app.include_router(frames_router)

    @app.get("/health", tags=["health"])
    def health() -> dict:
        return {"status": "ok"}

    return app


app = create_app()
