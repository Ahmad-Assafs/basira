import time
from dataclasses import asdict
from datetime import datetime

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from app.db.records import FrameQuery, FrameRepository, KeptFrame
from app.frames.pipeline import FrameProcessor
from app.vision.annotate import annotate

router = APIRouter(prefix="/frames", tags=["frames"])


def get_processor(request: Request) -> FrameProcessor:
    return request.app.state.processor


def get_store(request: Request) -> FrameRepository:
    return request.app.state.processor.store


def get_frame(request: Request, frame_id: int) -> KeptFrame:
    frame = get_store(request).get(frame_id)
    if frame is None:
        raise HTTPException(status_code=404, detail="Frame not found (it may have been deleted as too old)")
    return frame


def get_image(request: Request, frame_id: int) -> np.ndarray:
    image = get_store(request).image(frame_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Frame not found (it may have been deleted as too old)")
    return image


def unix_time(value: datetime) -> float:
    """Times without a timezone are taken as the server's local time."""
    return value.timestamp()


def frame_summary(frame: KeptFrame) -> dict:
    metrics = asdict(frame.metrics)
    metrics["dhash"] = f"{frame.metrics.dhash:016x}"
    return {
        "id": frame.id,
        "timestamp": frame.timestamp,
        "captured_at": datetime.fromtimestamp(frame.timestamp).astimezone().isoformat(timespec="milliseconds"),
        "reason": frame.reason,
        "enhancements": list(frame.enhancements),
        "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
        # None until OCR and object detection have run on this frame
        "analysis": asdict(frame.analysis) if frame.analysis else None,
        "image_url": f"/frames/{frame.id}.jpg",
        "annotated_url": f"/frames/{frame.id}/annotated.jpg",
    }


def jpeg_response(image: np.ndarray) -> Response:
    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode frame")
    return Response(content=jpeg.tobytes(), media_type="image/jpeg")


def frame_query(
    limit: int = Query(50, ge=1, le=500),
    minutes: float | None = Query(None, gt=0, description="Only frames from the last N minutes"),
    start: datetime | None = Query(None, description="Only frames at or after this time, e.g. 2026-10-31T14:05:00"),
    end: datetime | None = Query(None, description="Only frames before this time"),
    text: str | None = Query(None, min_length=1, description="Only frames whose OCR text contains this (Arabic or English)"),
    object: str | None = Query(None, min_length=1, description="Only frames where this object was detected, e.g. person"),
) -> FrameQuery:
    since = time.time() - minutes * 60 if minutes else None
    starts = [t for t in (since, unix_time(start) if start else None) if t is not None]
    return FrameQuery(
        start=max(starts) if starts else None,
        end=unix_time(end) if end else None,
        text=text,
        object=object,
        limit=limit,
    )


@router.get("")
def list_frames(request: Request, query: FrameQuery = Depends(frame_query)) -> list[dict]:
    """Stored frames, newest first. Filters combine: e.g. text=exit&minutes=10."""
    return [frame_summary(f) for f in get_store(request).search(query)]


@router.get("/stats")
def frame_stats(request: Request) -> dict:
    """Frames evaluated, kept and rejected (by reason), analysis status, and old-frame deletion."""
    analyzer = request.app.state.analyzer
    retention = request.app.state.retention
    return get_processor(request).stats() | {
        "analysis": analyzer.stats() if analyzer else None,
        "retention": retention.stats(),
    }


@router.get("/search")
def search_by_meaning(
    request: Request,
    q: str = Query(..., min_length=1, description="What to look for, in English, e.g. 'a red door' or 'something to sit on'"),
    min_similarity: float = Query(0.0, ge=-1, le=1, description="Leave out frames less similar than this"),
    query: FrameQuery = Depends(frame_query),
) -> list[dict]:
    """Frames that look like the description (CLIP), most similar first. Takes the same filters as /frames."""
    analyzer = request.app.state.analyzer
    if not analyzer or not analyzer.embedder:
        raise HTTPException(status_code=503, detail="Search by meaning is off (VISION_ENABLED or CLIP_ENABLED is false)")
    if not analyzer.embedder_ready:
        raise HTTPException(status_code=503, detail="The CLIP model is still loading, or failed to load (see /frames/stats)")
    embedding = analyzer.embedder.embed_text(q)
    results = get_store(request).search_similar(embedding, query)
    return [
        frame_summary(r.frame) | {"similarity": round(r.similarity, 4)} for r in results if r.similarity >= min_similarity
    ]


@router.get("/{frame_id}.jpg", responses={200: {"content": {"image/jpeg": {}}}})
def frame_image(request: Request, frame_id: int) -> Response:
    return jpeg_response(get_image(request, frame_id))


@router.get("/{frame_id}/annotated.jpg", responses={200: {"content": {"image/jpeg": {}}}})
def frame_annotated(request: Request, frame_id: int) -> Response:
    """The frame with boxes around detected objects (green) and text (blue)."""
    frame = get_frame(request, frame_id)
    if frame.analysis is None:
        raise HTTPException(status_code=409, detail="Frame not analyzed yet")
    return jpeg_response(annotate(get_image(request, frame_id), frame.analysis))


@router.get("/{frame_id}")
def frame_detail(request: Request, frame_id: int) -> dict:
    return frame_summary(get_frame(request, frame_id))
