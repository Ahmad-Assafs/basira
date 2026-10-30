import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.frames.pipeline import FrameProcessor, FrameStore
from app.frames.routes import router as frames_router
from app.stream.reader import StreamReader
from app.stream.routes import router as stream_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(reader: StreamReader | None = None) -> FastAPI:
    """Build the app. Tests pass their own reader; normally it reads the RTSP stream from settings."""
    reader = reader or StreamReader(settings.rtsp_url, reconnect_delay=settings.stream_reconnect_delay)
    processor = FrameProcessor(reader, FrameStore(settings.frame_buffer_size), sample_fps=settings.frame_sample_fps)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        reader.start()
        processor.start()
        yield
        processor.stop()
        reader.stop()

    app = FastAPI(title="Basira server", lifespan=lifespan)
    app.state.reader = reader
    app.state.processor = processor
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
