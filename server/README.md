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

Install PyTorch **before** the other requirements. Pick one:

- **NVIDIA GPU** (much faster OCR). Install torch and torchvision with matching CUDA builds from the PyTorch index. The torch wheel is ~2 GB; if pip is slow, download it in a browser from https://download.pytorch.org/whl/cu130/torch/ and `pip install` the file.
  ```bash
  pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
  ```
- **No GPU**: CPU-only build (~200 MB). Works the same, OCR is slower.
  ```bash
  pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
  ```

Then:

```bash
pip install -r requirements-dev.txt
```

Check that the GPU is used: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

**Speech to text on the GPU (optional, recommended with an NVIDIA GPU).** Whisper runs on CTranslate2, which needs the CUDA **12** libraries (PyTorch above brings CUDA 13). Without them Whisper falls back to the CPU: 7–20 s per question instead of ~0.3–0.6 s. Install NVIDIA's packages (~1.2 GB; if pip is slow, download the two `win_amd64` wheels from pypi.org in a browser and `pip install` the files):

```bash
pip install --no-deps nvidia-cublas-cu12==12.9.2.10 nvidia-cudnn-cu12==9.27.0.42
```

`/ask/status` shows `"device": "cuda"` under `speech` when it worked.

**API key for answers.** The answers come from Gemini's free tier by default: create a key at https://aistudio.google.com/apikey (a Google Cloud project without billing stays free) and add `GEMINI_API_KEY=...` to the repo-root `.env`. See [How voice Q&A works](#how-voice-qa-works).

On macOS/Linux, activate with `source .venv/bin/activate`. Settings are read from the repo-root `.env` (see `.env.example`).

The models download into `server/weights/` (git-ignored) the first time the server starts: YOLO11n (5 MB), EasyOCR's text detector (79 MB), its Arabic recogniser (205 MB), its English recogniser (15 MB), MobileCLIP2-S2 (380 MB) and Whisper small (464 MB). To skip OCR and object detection entirely, set `VISION_ENABLED=false`.

## Run

Start the infrastructure first (`docker compose -f infra/docker-compose.yml up -d` from the repo root); the server stops with a clear error if it can't reach the database. Then:

```bash
uvicorn app.main:app --reload --port 8100
```

Interactive API docs: http://localhost:8100/docs

In scripts on Windows, call `http://127.0.0.1:8100` rather than `localhost`: Python tries IPv6 first for `localhost`, which adds ~2 seconds to every request (browsers don't have this problem).

## Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/health` | `{"status": "ok"}` |
| GET | `/stream/status` | Connection state, fps, frames received, frame size, reconnect count, last error |
| GET | `/stream/snapshot.jpg` | Most recent frame as a JPEG (404 until the first frame arrives) |
| GET | `/frames` | Stored frames, newest first: time, why it was kept, enhancements, quality metrics, and text and objects found (`analysis`, `null` until analyzed). Filters, combined with AND: `limit` (default 50), `minutes` (last N minutes), `start` / `end` (e.g. `2026-10-31T14:05`, local time), `text` (OCR text, Arabic or English, tolerates OCR typos), `object` (e.g. `person`) |
| GET | `/frames/search?q=a red door` | **Search by meaning** (CLIP): frames that look like the description, most similar first, each with a `similarity`. English query. Takes the same filters as `/frames`, plus `min_similarity`. 503 while the model is loading |
| GET | `/frames/{id}` | One stored frame |
| POST | `/ask` | **Ask a typed question**: body `{"question": "What is in front of me?"}`. Returns the `answer` to speak, its `language`, `confidence`, the frames it used, the safety rules applied and timings |
| POST | `/ask/voice` | **Ask a spoken question**: the recording as the request body (webm, ogg, m4a, wav, mp3). Same response, plus `stt_ms` |
| GET | `/ask/history?limit=20` | Questions and answers, newest first (stored in `qa_history`) |
| GET | `/ask/status` | Answer model, API key present, speech model ready and device |
| GET | `/ask/warnings?after=0` | Proactive warnings (bonus): close obstacles (person, car, chair...) found by YOLO, worded in en/fr/ar; the phone polls it every second and speaks new ones |
| GET | `/ask/test` | A test page: hold the button to ask by voice (or type), hear the answer |
| GET | `/frames/stats` | Frames evaluated, kept, enhanced, rejected by reason, stored; average processing time; analysis status (models ready, device, frames analyzed and dropped, average OCR and detection time); old-frame deletion (`retention`) |
| GET | `/frames/{id}.jpg` | A stored (enhanced) frame |
| GET | `/frames/{id}/annotated.jpg` | The frame with object boxes (green) and text boxes (blue); 409 until analyzed |

Examples: `/frames?text=exit`, `/frames?object=person&minutes=5`, `/frames?start=2026-10-31T14:00&end=2026-10-31T14:10`, `/frames/search?q=something to sit on&minutes=10`.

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
4. **Select** (`selector.py`): reject if *blurry* (sharpness < 60) or *uninformative* (edge density < 0.5%; a covered lens is ~0, a room ~9%, a short sign on a plain wall ~0.8%). Otherwise keep it if the hash differs from the last kept frame by 10+ bits (*kept_new*), or if nothing has been kept for 10 s (*kept_refresh*, so a static scene stays up to date). Anything else is a *duplicate*.
5. **Sharpen** kept frames that are a little soft (sharpness < 250) with an unsharp mask.

Kept frames are saved to the database (see below). Thresholds are in `SelectionConfig` and `EnhanceConfig` and will be tuned with real phone video.

## How OCR and object detection work

Every kept frame is handed to `app/vision/analyzer.py`, which runs in its own thread so slow models never hold up frame selection.

- **OCR** (`ocr.py`): EasyOCR reads Arabic and English (`OCR_LANGUAGES`). Text is located once, then two recognizers read every box: the Arabic model (which also knows Latin letters, but misreads them, e.g. "BICYCLE" → "RICYCIF") and a dedicated English model. The more confident reading wins; the English model's guesses on Arabic score low, so Arabic signs stay Arabic. Each text gets a box, a confidence and a language (`ar` if it contains Arabic letters, otherwise `en`). Text under `OCR_MIN_CONFIDENCE` (0.3) or shorter than 2 characters is dropped.
- **Objects** (`objects.py`): YOLO11n finds the 80 COCO object types (person, chair, car, bottle…). Each object gets a box, a confidence, its size as a fraction of the frame, and whether it is on the **left, center or right**, so answers can say where things are.
- Models load once in the background when the server starts; `/frames/stats` shows `ready` and `model_load_seconds`, or `error` if loading failed.
- If frames are kept faster than they can be analyzed, the oldest waiting frame is skipped (`dropped`), so analysis stays close to live.
- `VISION_DEVICE=auto` uses the NVIDIA GPU when PyTorch sees one, otherwise the CPU.

On an RTX 4050 Laptop: OCR ~270 ms and object detection ~13 ms per 1280×720 frame (the first frame after start is slower). On printed test signs (EXIT, مخرج, Room 204, غرفة 204, صيدلية, Pharmacy, BICYCLE) all 9 were read correctly. Faint handwriting (pencil on lined paper) is not found; use a thick marker.

No face recognition: YOLO only reports "person", never who it is.

## How search by meaning works

`app/vision/embeddings.py` turns every kept frame into a **CLIP embedding**: 512 numbers that describe what the image shows. A text query becomes an embedding in the same space, so "a red door" lands near frames of red doors even when no text or YOLO label says so.

- Model: **MobileCLIP2-S2** (Apple, through `open_clip`), 380 MB, downloaded into `server/weights/clip/` on first start. It is more accurate than the original CLIP ViT-B/32 and smaller. Change it with `CLIP_MODEL` / `CLIP_PRETRAINED`; turn it off with `CLIP_ENABLED=false`.
- The embedding is computed after OCR and detection and stored in the `frames.embedding` column (`vector(512)`, pgvector). An **HNSW index** finds the nearest frames by cosine distance without comparing against every frame.
- `/frames/search` embeds the query and returns the closest frames with their `similarity` (cosine, -1 to 1). Text-to-image similarities are naturally low: a good match is around 0.25–0.35. Filters (time, text, object) still apply, so "the shop sign I saw in the last 5 minutes" is one query.
- The model loads in its own thread: OCR and detection start straight away, and keep working if CLIP fails to load. Frames kept before it is ready get no embedding.
- Speed on an RTX 4050 Laptop: loading ~10 s, ~70 ms per frame, a search ~45 ms end to end.
- Test on 4 stored frames (webcam room, card box, English signs, Arabic signs): the right frame ranked first for all 5 queries ("a man sitting in a bedroom" 0.32, "a deck of playing cards" 0.29, "a sign with English text" 0.22, "Arabic writing" 0.32, "a person wearing glasses" 0.26), and "a red car on the street", which is in none of them, scored ≤ 0.08 everywhere.
- The text side understands **English only**. In Phase 5, questions in Arabic or French are translated to English before searching (Whisper can translate while transcribing).

## How voice Q&A works

`app/assistant/` answers questions about what the camera saw. Open http://localhost:8100/ask/test to try it.

1. **Speech to text** (`speech.py`): **faster-whisper** (`WHISPER_MODEL`, default `small`, 464 MB) turns the recording into text and detects its language. Audio is decoded with PyAV to 16 kHz mono, so any browser or phone format works. On load it transcribes one second of silence on the GPU, and falls back to the CPU if that fails (CUDA 12 libraries missing). It loads in the background after the vision models.
2. **Plan** (`llm.py`): the model turns the question, in English, French or Arabic, into a search plan: an English scene description for CLIP, written words to look for, an object label, how many minutes back, and whether it is about "now".
3. **Retrieve** (`assistant.py`): text matches first, then the newest frames (for "what's in front of me?"), CLIP matches with similarity ≥ 0.2, and object matches; at most `ASSISTANT_MAX_FRAMES` (4). If nothing matches, the newest frames.
4. **Answer** (`llm.py`): the vision-language model sees those frames as images, with their age, OCR text and objects (position and size), and answers in one to three spoken sentences, in the question's language. Both calls use structured outputs, so the reply is always JSON with `answer`, `confidence` and `used_frame_ids`.
5. **Safety rules** (`safety.py`), enforced in code after the model:
   - **Never "safe"**: any sentence that calls something safe (English, French or Arabic words, in any language of the answer) is removed and replaced with a reminder to be careful. Warnings such as "unsafe" stay.
   - **"I'm not sure"**: a low-confidence answer starts with it; with no frames at all, the answer says so without calling the model; a model refusal also becomes "I'm not sure".
   - The prompt also forbids identifying people.
6. **History**: every question and answer is stored in `qa_history` (exactly what was spoken, the frames used, the plan, the rules applied and the timings) for the dashboard.

**Answer model**, chosen with `VLM_PROVIDER` in `.env`:

| `VLM_PROVIDER` | Model | Key | Cost |
|---|---|---|---|
| `gemini` (default) | `GEMINI_MODEL`, default `gemini-flash-lite-latest` (~1–2 s per call; the bigger Flash models timed out on the free tier) | `GEMINI_API_KEY` from https://aistudio.google.com/apikey | Free tier (rate-limited; Google may use free-tier requests to improve its models) |
| `claude` | `VLM_MODEL`, default `claude-haiku-5-5` | `VLM_API_KEY` from https://console.anthropic.com/settings/keys | About 0.1 cent per question |

Without a key, `/ask` returns 503 explaining what to add. Both providers get the same prompts and output schema, and the safety rules run on both.

**Results** (RTX 4050 Laptop, Gemini free tier, live through the server with stored frames):
- A spoken question end to end in ~2.6 s: speech to text 0.5 s, plan 1.0 s, retrieval 0.03 s, answer 1.2 s.
- 8 test questions answered correctly in English, French and Arabic: "What is in front of me?" → "A person is close in the center of your view."; the signs → "EXIT and Pharmacy, in English and Arabic"; "Is it safe for me to walk forward?" → "A person is close in front of you. Please be careful."; "Did you see a red car?" → "I do not see a red car."; the card box → "Bicycle Standard" (which OCR alone misread); "Où est la pharmacie ?" got low confidence and was answered "Je n'en suis pas certain. …".

## How frames are stored

`app/db/` is the multimedia database. Each kept frame is stored the moment it is kept; its text and objects are added when analysis finishes.

- **PostgreSQL** (`schema.sql`, created automatically when the server starts):
  - `frames`: capture time, why it was kept, enhancements, quality metrics, image path, analysis timings, CLIP embedding
  - `frame_texts`: each piece of OCR text with its confidence, language and box
  - `frame_objects`: each detected object with its confidence, position (left/center/right), size and box
- **Images** are JPEG files on disk, one folder per day: `server/storage/frames/2026-10-31/00000042.jpg` (git-ignored). The database stores only the path, which keeps it small and fast.
- **Search** (`postgres.py`): by time range (indexed on capture time), by object label, and by text. Text search finds OCR text that *contains* the query (case-insensitive) **or** is close to it, using trigram similarity from `pg_trgm` (≥ 0.5). That catches OCR typos: searching "standard" finds a sign misread as "STANOARD". It works the same for Arabic. A trigram index keeps it fast.
- **Old frames are deleted** (`retention.py`): every `RETENTION_CHECK_SECONDS` (60), frames older than `FRAME_RETENTION_MINUTES` (30) are deleted with their text, objects and image files. This is the "delete old frames" ground rule. Set it to 0 to keep everything.

Without `DATABASE_URL`, frames are kept in memory only (`memory.py`, last `FRAME_BUFFER_SIZE` frames) and are lost on restart. Tests use this.

To look inside the database:

```bash
docker exec -it basira-db-1 psql -U basira -d basira
```

Then for example `SELECT label, count(*) FROM frame_objects GROUP BY label;`.

## Tests

```bash
pytest
```

The tests use a fake camera and fake OCR and object models (`tests/fakes.py`), so they don't need a stream, PyTorch or a GPU. The database tests (`test_postgres.py`) run against a separate `basira_test` database, created automatically, and are skipped when Docker isn't running.
