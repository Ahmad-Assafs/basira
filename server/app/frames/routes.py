from dataclasses import asdict

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request, Response

from app.frames.pipeline import FrameProcessor, KeptFrame
from app.vision.annotate import annotate

router = APIRouter(prefix="/frames", tags=["frames"])


def get_processor(request: Request) -> FrameProcessor:
    return request.app.state.processor


def get_frame(request: Request, frame_id: int) -> KeptFrame:
    frame = get_processor(request).store.get(frame_id)
    if frame is None:
        raise HTTPException(status_code=404, detail="Frame not found (it may have been dropped from the buffer)")
    return frame


def frame_summary(frame: KeptFrame) -> dict:
    metrics = asdict(frame.metrics)
    metrics["dhash"] = f"{frame.metrics.dhash:016x}"
    return {
        "id": frame.id,
        "timestamp": frame.timestamp,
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


@router.get("")
def list_frames(request: Request, limit: int = Query(50, ge=1, le=500)) -> list[dict]:
    """Kept frames, newest first."""
    return [frame_summary(f) for f in get_processor(request).store.recent(limit)]


@router.get("/stats")
def frame_stats(request: Request) -> dict:
    """How many frames were evaluated, kept and rejected (by reason), and how analysis is doing."""
    analyzer = request.app.state.analyzer
    return get_processor(request).stats() | {"analysis": analyzer.stats() if analyzer else None}


@router.get("/{frame_id}.jpg", responses={200: {"content": {"image/jpeg": {}}}})
def frame_image(request: Request, frame_id: int) -> Response:
    return jpeg_response(get_frame(request, frame_id).image)


@router.get("/{frame_id}/annotated.jpg", responses={200: {"content": {"image/jpeg": {}}}})
def frame_annotated(request: Request, frame_id: int) -> Response:
    """The frame with boxes around detected objects (green) and text (blue)."""
    frame = get_frame(request, frame_id)
    if frame.analysis is None:
        raise HTTPException(status_code=409, detail="Frame not analyzed yet")
    return jpeg_response(annotate(frame.image, frame.analysis))
