-- Applied on every server start; every statement is safe to run again.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- One row per kept frame. The image itself is a JPEG file under server/storage/frames/.
CREATE TABLE IF NOT EXISTS frames (
    id           bigserial PRIMARY KEY,
    captured_at  timestamptz NOT NULL,
    reason       text NOT NULL,             -- kept_new or kept_refresh
    enhancements text[] NOT NULL DEFAULT '{}',
    metrics      jsonb NOT NULL,            -- sharpness, brightness, contrast, edge_density, dhash
    image_path   text NOT NULL,
    analyzed     boolean NOT NULL DEFAULT false,
    ocr_ms       real,
    detect_ms    real
);
CREATE INDEX IF NOT EXISTS frames_captured_at_idx ON frames (captured_at DESC);
-- CLIP embedding of the image (MobileCLIP2-S2), for search by meaning. NULL until computed.
ALTER TABLE frames ADD COLUMN IF NOT EXISTS embedding vector(512);
-- HNSW index: nearest neighbours by cosine distance without scanning every frame
CREATE INDEX IF NOT EXISTS frames_embedding_idx ON frames USING hnsw (embedding vector_cosine_ops);

-- Text read by OCR. Deleting a frame deletes its text and objects.
CREATE TABLE IF NOT EXISTS frame_texts (
    id         bigserial PRIMARY KEY,
    frame_id   bigint NOT NULL REFERENCES frames (id) ON DELETE CASCADE,
    text       text NOT NULL,
    confidence real NOT NULL,
    language   text NOT NULL,
    box        integer[] NOT NULL           -- x1, y1, x2, y2
);
CREATE INDEX IF NOT EXISTS frame_texts_frame_idx ON frame_texts (frame_id);
-- Trigram index: finds text containing the query, and near misses (OCR typos), in any language
CREATE INDEX IF NOT EXISTS frame_texts_text_trgm_idx ON frame_texts USING gin (text gin_trgm_ops);

-- Objects found by YOLO
CREATE TABLE IF NOT EXISTS frame_objects (
    id         bigserial PRIMARY KEY,
    frame_id   bigint NOT NULL REFERENCES frames (id) ON DELETE CASCADE,
    label      text NOT NULL,
    confidence real NOT NULL,
    position   text NOT NULL,               -- left, center or right
    area       real NOT NULL,               -- fraction of the frame
    box        integer[] NOT NULL
);
CREATE INDEX IF NOT EXISTS frame_objects_frame_idx ON frame_objects (frame_id);
CREATE INDEX IF NOT EXISTS frame_objects_label_idx ON frame_objects (label);

-- Questions and answers, for the dashboard's Q&A history. frame_ids is not a foreign key:
-- the frames are deleted after the retention window, the history is kept.
CREATE TABLE IF NOT EXISTS qa_history (
    id            bigserial PRIMARY KEY,
    asked_at      timestamptz NOT NULL,
    question      text NOT NULL,
    language      text NOT NULL,
    answer        text NOT NULL,             -- exactly what the phone speaks
    confidence    text NOT NULL,             -- high, medium or low
    frame_ids     bigint[] NOT NULL DEFAULT '{}',
    plan          jsonb,                     -- the search plan the model made
    rules_applied text[] NOT NULL DEFAULT '{}',
    timings       jsonb NOT NULL DEFAULT '{}',
    source        text NOT NULL              -- voice or text
);
CREATE INDEX IF NOT EXISTS qa_history_asked_at_idx ON qa_history (asked_at DESC);
