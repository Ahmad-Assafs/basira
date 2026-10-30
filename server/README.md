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

## How the stream reader works

`app/stream/reader.py` runs a background thread that reads `RTSP_URL` with OpenCV (over TCP, matching MediaMTX).

- It keeps only the **latest frame**, so anything that uses frames always sees the live picture and never falls behind.
- If nothing is publishing yet, or the stream drops, it retries every `STREAM_RECONNECT_DELAY` seconds (default 2).
- Opening and reading time out after 5 seconds, so a dead stream never hangs the server.

To test without a phone, publish the FFmpeg test pattern from [infra/README.md](../infra/README.md).

## Tests

```bash
pytest
```

The tests use a fake camera (`tests/fakes.py`), so they don't need Docker or a stream.
