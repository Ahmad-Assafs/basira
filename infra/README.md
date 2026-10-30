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

## Test the stream without a phone

Publish a test pattern with FFmpeg, then open `http://localhost:8889/live` in a browser:

```bash
ffmpeg -re -f lavfi -i testsrc=size=1280x720:rate=30 -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 30 -f rtsp -rtsp_transport tcp rtsp://localhost:8554/live
```

`-g 30` sends a keyframe every second. HLS can only start a segment on a keyframe, so a long keyframe interval makes `index.m3u8` return 404 for several seconds.

> The MediaMTX config allows anyone on the local network to publish and read. That's fine for development; don't expose these ports to the internet.
