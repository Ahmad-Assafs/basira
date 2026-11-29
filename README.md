<img src="server/app/static/logo-mark.svg" alt="Basira logo" width="72">

# Basira (بصيرة)

**An AI that describes the world out loud** — a voice assistant with eyes for blind and visually impaired people.

A phone streams live video to a server. The server keeps only the useful frames, reads text (OCR), detects objects, and stores everything in a multimedia database. The user asks a question by voice — *"What's in front of me?"*, *"What was written on the door I just passed?"* — and hears a short, honest answer spoken back.

> ⚠️ Basira is a **helper, not a replacement** for a white cane or guide dog. It never says something is "safe", and it says *"I'm not sure"* when the evidence is weak.

Multimedia Database and Image Processing — Fall 2026/2027.

**Design:** logo, colors and screens are in the Figma file [Basira — Logo & UI](https://www.figma.com/design/CyFBwYwgGuyukCIuvzMKEJ). The name means *insight* in Arabic; the logo is an eye whose iris is a warm light. The UI is dark and high-contrast by default for low-vision users, with large touch targets and right-to-left layout for Arabic. Try it at http://localhost:8100/ask/test.

## How it works

| Step | What happens |
|---|---|
| 1. Stream | The phone sends live video to the server (WebRTC via MediaMTX). |
| 2. Remember | The server picks useful frames, enhances them, reads text, spots objects and saves everything in the database. |
| 3. Ask | The user asks a question by voice. |
| 4. Answer | The server finds the relevant frames, a vision-language model writes a short answer, and the phone speaks it aloud. |

## Repository layout

```
basira/
├── server/      # Python FastAPI backend: frame selection, OCR, objects, DB, speech-to-text, AI answers
├── mobile/      # React Native (Expo dev build) app: camera streaming, voice input, spoken answers
├── dashboard/   # React + Vite web dashboard: live stream, frame timeline, Q&A history
├── infra/       # docker-compose: PostgreSQL + pgvector, MediaMTX
└── docs/        # Project overview, test results (docs/results), presentation
```

## Tech stack

| Area | Technology |
|---|---|
| Backend | Python 3.12, FastAPI |
| Streaming | MediaMTX (WebRTC / RTSP / HLS) |
| Mobile | React Native (Expo SDK 58, EAS development build), react-native-webrtc (WHIP), expo-audio, expo-speech |
| Image processing | OpenCV (sharpness, novelty, enhancement); YuNet face detector, only to pixelate faces |
| OCR | EasyOCR: Arabic and English models (French is read by the Latin model) |
| Object detection | YOLO11n (ultralytics), on the GPU |
| Multimedia database | PostgreSQL + pgvector + pg_trgm; MobileCLIP2-S2 embeddings (512-d, HNSW index) for search by meaning |
| Speech-to-text | faster-whisper `small` (GPU, CPU fallback) |
| Text-to-speech | Supertonic 3 on the server (ONNX, voice `F1`, EN/FR/AR); the phone's own voices if it is not loaded (`SERVER_VOICE=false` turns it off). About 2 s a sentence on the CPU, 0.1–0.3 s on an NVIDIA GPU after `pip uninstall onnxruntime` + `pip install onnxruntime-gpu==1.31.1` |
| Answers | Google Gemini `gemini-flash-lite-latest` (free tier); Claude Haiku optional (`VLM_PROVIDER=claude`) |
| Dashboard | React + Vite, GSAP, Lenis, React Bits |

## Ground rules

- No face recognition. Faces are pixelated before a frame is stored, so the database, dashboard and answer model never see an identifiable face (`BLUR_FACES`).
- Obstacle warnings say roughly how far away the obstacle is (from its size in the frame; `CAMERA_FOV_DEGREES` calibrates it), and the phone vibrates once for left, long for ahead, twice for right.
- Keep only what is needed; old frames are deleted automatically.
- Test only with people who agree.

## Git workflow

- `main` — stable, deployed code only. No direct pushes.
- `dev` — integration branch for the team.
- `feature/<name>` — one branch per task, branched from `dev`, merged back to `dev` through a pull request reviewed by a teammate.
- When `dev` is stable and deployed, it is merged into `main` and tagged (`v0.1`, `v1.0`, …).

```bash
git checkout dev
git pull
git checkout -b feature/my-task
# ...work, commit...
git push -u origin feature/my-task
# open a pull request into dev
```

## Getting started

### Prerequisites

- Git, Python 3.12, Node.js 20+
- Docker Desktop (WSL 2 engine on Windows)
- FFmpeg
- An Android phone (7.0+) on the same network as the laptop; a free Expo account for the cloud build (no Android Studio needed)

### 1. Configuration

```bash
cp .env.example .env
```

Set `MTX_WEBRTCADDITIONALHOSTS` to your laptop's Wi-Fi IP. Never commit `.env`.

### 2. Infrastructure (database + streaming server)

```bash
docker compose -f infra/docker-compose.yml up -d
```

See [infra/README.md](infra/README.md) for ports and how to test the stream without a phone.

### 3. Backend server

```bash
cd server
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8100
```

Check http://localhost:8100/stream/status. See [server/README.md](server/README.md) for details.

### 4. Dashboard

In `dashboard/`: `npm install`, then `npm run dev`, and open http://localhost:5173. See [dashboard/README.md](dashboard/README.md).

### 5. Phone app

Build and install the Android app once, then run it: see [mobile/README.md](mobile/README.md). Start the server with `--host 0.0.0.0` so the phone can reach it.

## Team

| Member | Responsibilities |
|---|---|
| Ahmad Assaf | Streaming and frame selection, image processing, OCR and object detection, multimedia database, voice Q&A and safety rules, mobile app, web dashboard, logo and UI design |
| _Teammate_ | User test sessions and test results |
