# infra

Local infrastructure, run with Docker Compose:

| Service | Image | What it does |
|---|---|---|
| `db` | `pgvector/pgvector:pg17` | PostgreSQL 17 with `vector` (search by meaning) and `pg_trgm` (fuzzy OCR text search) |
| `mediamtx` | `bluenviron/mediamtx:1.21.3` | Streaming server: receives the phone's video and serves it to the backend and dashboard |

## Start / stop

From the repo root:

```bash
docker compose -f infra/docker-compose.yml up -d
```
```bash
docker compose -f infra/docker-compose.yml ps
```
```bash
docker compose -f infra/docker-compose.yml down
```

`down` keeps the database. To wipe it as well (re-runs `db/init/*.sql`), add `-v`.

## Ports

| Port | Protocol | Used by |
|---|---|---|
| 5432 | PostgreSQL | backend |
| 8554 | RTSP | backend reads frames from `rtsp://localhost:8554/live` |
| 8889 | WebRTC (HTTP) | phone publishes to `http://<laptop-ip>:8889/live/whip`, dashboard plays `http://localhost:8889/live` |
| 8189 | WebRTC media (UDP) | phone and browser video traffic |
| 8888 | HLS | browser fallback: `http://localhost:8888/live` |
| 9997 | HTTP API | stream status: `http://localhost:9997/v3/paths/list` |

## Phone on the same Wi-Fi

Set `MTX_WEBRTCADDITIONALHOSTS` in `.env` to the laptop's Wi-Fi IPv4 address (`ipconfig`), then restart MediaMTX:

```bash
docker compose -f infra/docker-compose.yml up -d --force-recreate mediamtx
```

If the phone can't connect, allow ports 8889 (TCP) and 8189 (UDP) through Windows Firewall on private networks.

## Video codec: publish H.264

The backend reads the stream with OpenCV, which decodes **H.264** (and VP8) but not AV1. Browsers sometimes pick AV1 by default for WebRTC. If the server logs `cannot open stream` while http://localhost:9997/v3/paths/list shows the stream as ready, check the `tracks` there and publish H.264 instead. The phone app must publish H.264 too; every phone can encode it in hardware.

## Test with the laptop webcam

Open http://localhost:8889/live/publish in Chrome, set **Video codec** to **H264**, untick the microphone, and click **Publish**.

## Test with a phone before the app exists

The phone's browser can't use that publish page: browsers only give camera access to `localhost` or HTTPS pages. Use a free streaming app instead, such as **Larix Broadcaster** (Android and iOS):

1. Phone and laptop on the same Wi-Fi.
2. In Larix, add a connection with URL `rtsp://<laptop-ip>:8554/live` (e.g. `rtsp://192.168.10.32:8554/live`) and set the video codec to **H.264**.
3. Allow port 8554 (TCP) through Windows Firewall on private networks, then start streaming.

The server reads it exactly like the webcam. Questions can then be asked from the laptop at http://localhost:8100/ask/test while the phone films.

## Test the stream without a phone

Publish a test pattern with FFmpeg, then open `http://localhost:8889/live` in a browser:

```bash
ffmpeg -re -f lavfi -i testsrc=size=1280x720:rate=30 -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 30 -f rtsp -rtsp_transport tcp rtsp://localhost:8554/live
```

`-g 30` sends a keyframe every second. HLS can only start a segment on a keyframe, so a long keyframe interval makes `index.m3u8` return 404 for several seconds.

> The MediaMTX config allows anyone on the local network to publish and read. That's fine for development; don't expose these ports to the internet.
