import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.frames.pipeline import FrameProcessor, FrameStore
from app.frames.routes import router as frames_router
from app.stream.reader import StreamReader
from app.stream.routes import router as stream_router
from app.vision.analyzer import FrameAnalyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(reader: StreamReader | None = None, analyzer: FrameAnalyzer | None = None, store: FrameStore | None = None) -> FastAPI:
    """Build the app. Tests pass their own reader and analyzer; normally they come from settings."""
    reader = reader or StreamReader(settings.rtsp_url, reconnect_delay=settings.stream_reconnect_delay)
    if store is None:  # Not `store or ...`: an empty FrameStore is falsy (it has __len__)
        store = FrameStore(settings.frame_buffer_size)
    if analyzer is None and settings.vision_enabled:
        from app.vision.factory import build_analyzer  # Imports PyTorch

        analyzer = build_analyzer(store, settings)
    processor = FrameProcessor(
        reader,
        store,
        sample_fps=settings.frame_sample_fps,
        on_kept=analyzer.submit if analyzer else None,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        reader.start()
        processor.start()
        if analyzer:
            analyzer.start()
        yield
        if analyzer:
            analyzer.stop()
        processor.stop()
        reader.stop()

    app = FastAPI(title="Basira server", lifespan=lifespan)
    app.state.reader = reader
    app.state.processor = processor
    app.state.analyzer = analyzer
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
