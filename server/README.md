# server

Python FastAPI backend: frame selection, OCR, object detection, multimedia database, speech-to-text and AI answers.

## Setup

From the `server/` folder (Python 3.12):

```bash
python -m venv .venv
```
```bash
.venv\Scripts\activate
```
```bash
pip install -r requirements-dev.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`. Settings are read from the repo-root `.env` (see `.env.example`).

## Run

Start the infrastructure first (`docker compose -f infra/docker-compose.yml up -d` from the repo root), then:

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive API docs: http://localhost:8000/docs

## Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/health` | `{"status": "ok"}` |
| GET | `/stream/status` | Connection state, fps, frames received, frame size, reconnect count, last error |
| GET | `/stream/snapshot.jpg` | Most recent frame as a JPEG (404 until the first frame arrives) |
| GET | `/frames?limit=50` | Kept frames, newest first: time, why it was kept, enhancements applied, quality metrics |
| GET | `/frames/stats` | Frames evaluated, kept, enhanced, and rejected by reason; average processing time |
| GET | `/frames/{id}.jpg` | A kept (enhanced) frame |

## How the stream reader works

`app/stream/reader.py` runs a background thread that reads `RTSP_URL` with OpenCV (over TCP, matching MediaMTX).

- It keeps only the **latest frame**, so anything that uses frames always sees the live picture and never falls behind.
- If nothing is publishing yet, or the stream drops, it retries every `STREAM_RECONNECT_DELAY` seconds (default 2).
- Opening and reading time out after 5 seconds, so a dead stream never hangs the server.

To test without a phone, publish the FFmpeg test pattern from [infra/README.md](../infra/README.md).

## How frame selection works

The stream runs at ~30 fps, but consecutive frames are almost identical. `app/frames/` checks `FRAME_SAMPLE_FPS` frames per second (default 5) and keeps only the useful ones: **sharp, new and informative**.

For each sampled frame (`pipeline.process_frame`):

1. **Measure** (`quality.py`, on a 640 px wide grayscale copy so thresholds don't depend on resolution):
   - *sharpness*: variance of the Laplacian (edges respond strongly; blur flattens them)
   - *brightness* and *contrast*: mean and standard deviation of gray levels
   - *edge density*: fraction of Canny edge pixels (a blank wall or covered lens has almost none)
   - *dHash*: a 64-bit perceptual hash; similar-looking frames differ in only a few bits
2. **Too dark?** Brightness under 20 can't be recovered, so the frame is rejected.
3. **Fix lighting** (`enhance.py`): dark frames get gamma brightening, and dark or flat frames get CLAHE (local contrast on the lightness channel only, so colours stay natural). The frame is measured again, because a dark frame always looks blurry until it's brightened. The hash is kept from the original, since CLAHE would make the same scene hash differently every frame.
4. **Select** (`selector.py`): reject if *blurry* (sharpness < 60) or *uninformative* (edge density < 1%). Otherwise keep it if the hash differs from the last kept frame by 10+ bits (*kept_new*), or if nothing has been kept for 10 s (*kept_refresh*, so a static scene stays up to date). Anything else is a *duplicate*.
5. **Sharpen** kept frames that are a little soft (sharpness < 250) with an unsharp mask.

Kept frames are held in a ring buffer of `FRAME_BUFFER_SIZE` frames (default 300) until the database is added. Thresholds are in `SelectionConfig` and `EnhanceConfig` and will be tuned with real phone video.

## Tests

```bash
pytest
```

The tests use a fake camera (`tests/fakes.py`), so they don't need Docker or a stream.
