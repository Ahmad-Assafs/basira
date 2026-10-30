from dataclasses import asdict

import cv2
from fastapi import APIRouter, HTTPException, Query, Request, Response

from app.frames.pipeline import FrameProcessor, KeptFrame

router = APIRouter(prefix="/frames", tags=["frames"])


def get_processor(request: Request) -> FrameProcessor:
    return request.app.state.processor


def frame_summary(frame: KeptFrame) -> dict:
    metrics = asdict(frame.metrics)
    metrics["dhash"] = f"{frame.metrics.dhash:016x}"
    return {
        "id": frame.id,
        "timestamp": frame.timestamp,
        "reason": frame.reason,
        "enhancements": list(frame.enhancements),
        "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
        "image_url": f"/frames/{frame.id}.jpg",
    }


@router.get("")
def list_frames(request: Request, limit: int = Query(50, ge=1, le=500)) -> list[dict]:
    """Kept frames, newest first."""
    return [frame_summary(f) for f in get_processor(request).store.recent(limit)]


@router.get("/stats")
def frame_stats(request: Request) -> dict:
    """How many frames were evaluated, kept and rejected (by reason)."""
    return get_processor(request).stats()


@router.get("/{frame_id}.jpg", responses={200: {"content": {"image/jpeg": {}}}})
def frame_image(request: Request, frame_id: int) -> Response:
    frame = get_processor(request).store.get(frame_id)
    if frame is None:
        raise HTTPException(status_code=404, detail="Frame not found (it may have been dropped from the buffer)")
    ok, jpeg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode frame")
    return Response(content=jpeg.tobytes(), media_type="image/jpeg")
