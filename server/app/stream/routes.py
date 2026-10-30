from dataclasses import asdict

import cv2
from fastapi import APIRouter, HTTPException, Request, Response

from app.stream.reader import StreamReader

router = APIRouter(prefix="/stream", tags=["stream"])


def get_reader(request: Request) -> StreamReader:
    return request.app.state.reader


@router.get("/status")
def stream_status(request: Request) -> dict:
    """Connection state, fps and frame size of the live stream (for the dashboard)."""
    return asdict(get_reader(request).status())


@router.get("/snapshot.jpg", responses={200: {"content": {"image/jpeg": {}}}})
def stream_snapshot(request: Request) -> Response:
    """The most recent frame from the stream, as a JPEG."""
    frame = get_reader(request).latest()
    if frame is None:
        raise HTTPException(status_code=404, detail="No frame received yet")
    ok, jpeg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode frame")
    return Response(
        content=jpeg.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store", "X-Frame-Timestamp": str(frame.timestamp)},
    )
