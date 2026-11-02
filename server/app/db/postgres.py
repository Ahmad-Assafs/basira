"""The multimedia database: frames, OCR text and objects in PostgreSQL, images on disk."""

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout

from app.db.images import ImageFiles
from app.db.records import FrameQuery, KeptFrame, QARecord, SimilarFrame
from app.frames.quality import FrameMetrics
from app.frames.selector import Reason
from app.vision.results import DetectedObject, FrameAnalysis, TextItem

log = logging.getLogger(__name__)

SCHEMA = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
# How alike OCR text must be to the query to count as a match when it doesn't contain it
# exactly (pg_trgm word_similarity, 0-1). 0.5 accepts "STANOARD" for "STANDARD".
TEXT_SIMILARITY = 0.5

FRAME_COLUMNS = "id, extract(epoch FROM captured_at)::float8, reason, enhancements, metrics, analyzed, ocr_ms, detect_ms"


class DatabaseUnavailable(RuntimeError):
    pass


def metrics_to_json(metrics: FrameMetrics) -> dict:
    return {
        "sharpness": metrics.sharpness,
        "brightness": metrics.brightness,
        "contrast": metrics.contrast,
        "edge_density": metrics.edge_density,
        "dhash": f"{metrics.dhash:016x}",  # 64-bit unsigned doesn't fit a JSON-safe integer
    }


def metrics_from_json(data: dict) -> FrameMetrics:
    return FrameMetrics(
        data["sharpness"], data["brightness"], data["contrast"], data["edge_density"], int(data["dhash"], 16)
    )


def like_pattern(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def vector_literal(embedding: np.ndarray) -> str:
    """pgvector's text format, e.g. '[0.1,0.2]', so no extra driver package is needed."""
    return "[" + ",".join(f"{x:.7g}" for x in embedding.ravel()) + "]"


# The FrameQuery filters as SQL, shared by plain and similarity search
FILTERS = """
    (%(start)s::float8 IS NULL OR captured_at >= to_timestamp(%(start)s))
    AND (%(end)s::float8 IS NULL OR captured_at < to_timestamp(%(end)s))
    AND (%(text)s::text IS NULL OR EXISTS (
          SELECT 1 FROM frame_texts t WHERE t.frame_id = f.id
            AND (t.text ILIKE %(pattern)s OR word_similarity(%(text)s, t.text) >= %(similarity)s)))
    AND (%(object)s::text IS NULL OR EXISTS (
          SELECT 1 FROM frame_objects o WHERE o.frame_id = f.id AND lower(o.label) = lower(%(object)s)))
"""


def filter_params(query: FrameQuery) -> dict:
    return {
        "start": query.start,
        "end": query.end,
        "text": query.text or None,
        "pattern": like_pattern(query.text) if query.text else None,
        "similarity": TEXT_SIMILARITY,
        "object": query.object or None,
        "limit": query.limit,
    }


class PostgresFrameStore:
    def __init__(self, url: str, images: ImageFiles, max_connections: int = 4) -> None:
        self._url = url
        self.images = images
        self._pool = ConnectionPool(url, min_size=1, max_size=max_connections, open=False)

    def open(self) -> None:
        """Connects and creates the tables if needed. Raises DatabaseUnavailable if Postgres can't be reached."""
        try:
            self._pool.open(wait=True, timeout=10)
        except PoolTimeout as exc:
            self._pool.close()
            raise DatabaseUnavailable(
                "Cannot connect to PostgreSQL. Is Docker running? "
                "Start it with: docker compose -f infra/docker-compose.yml up -d"
            ) from exc
        with self._pool.connection() as conn:
            conn.execute(SCHEMA)
        log.info("Database ready, images in %s", self.images.root)

    def close(self) -> None:
        self._pool.close()

    def add(
        self, timestamp: float, image: np.ndarray, metrics: FrameMetrics, reason: Reason, enhancements: list[str]
    ) -> KeptFrame:
        with self._pool.connection() as conn:  # One transaction: no row without its image
            (frame_id,) = conn.execute(
                "INSERT INTO frames (captured_at, reason, enhancements, metrics, image_path) "
                "VALUES (to_timestamp(%s), %s, %s, %s, '') RETURNING id",
                (timestamp, str(reason), list(enhancements), Jsonb(metrics_to_json(metrics))),
            ).fetchone()
            path = self.images.save(frame_id, timestamp, image)
            conn.execute("UPDATE frames SET image_path = %s WHERE id = %s", (path, frame_id))
        return KeptFrame(frame_id, timestamp, image, metrics, reason, tuple(enhancements))

    def set_analysis(self, frame_id: int, analysis: FrameAnalysis) -> None:
        """Stores OCR/object results. Does nothing if the frame has already been deleted."""
        with self._pool.connection() as conn:
            updated = conn.execute(
                "UPDATE frames SET analyzed = true, ocr_ms = %s, detect_ms = %s WHERE id = %s",
                (analysis.ocr_ms, analysis.detect_ms, frame_id),
            ).rowcount
            if not updated:
                return
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO frame_texts (frame_id, text, confidence, language, box) VALUES (%s, %s, %s, %s, %s)",
                    [(frame_id, t.text, t.confidence, t.language, list(t.box)) for t in analysis.texts],
                )
                cur.executemany(
                    "INSERT INTO frame_objects (frame_id, label, confidence, position, area, box) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    [(frame_id, o.label, o.confidence, o.position, o.area, list(o.box)) for o in analysis.objects],
                )

    def set_embedding(self, frame_id: int, embedding: np.ndarray) -> None:
        with self._pool.connection() as conn:
            conn.execute("UPDATE frames SET embedding = %s::vector WHERE id = %s", (vector_literal(embedding), frame_id))

    def search(self, query: FrameQuery) -> list[KeptFrame]:
        sql = f"SELECT {FRAME_COLUMNS} FROM frames f WHERE {FILTERS} ORDER BY captured_at DESC LIMIT %(limit)s"
        with self._pool.connection() as conn:
            rows = conn.execute(sql, filter_params(query)).fetchall()
            return self._to_frames(conn, rows)

    def search_similar(self, embedding: np.ndarray, query: FrameQuery) -> list[SimilarFrame]:
        """Frames whose image embedding is closest to `embedding` (cosine), most similar first."""
        sql = f"""
            SELECT {FRAME_COLUMNS}, 1 - (embedding <=> %(embedding)s::vector) AS similarity FROM frames f
            WHERE embedding IS NOT NULL AND {FILTERS}
            ORDER BY embedding <=> %(embedding)s::vector
            LIMIT %(limit)s
        """
        params = filter_params(query) | {"embedding": vector_literal(embedding)}
        with self._pool.connection() as conn:
            # With filters (e.g. last 5 minutes), keep walking the HNSW index until `limit` matches are found
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = conn.execute(sql, params).fetchall()
            frames = self._to_frames(conn, [row[:-1] for row in rows])
        results = [SimilarFrame(frame, float(row[-1])) for frame, row in zip(frames, rows)]
        return sorted(results, key=lambda s: s.similarity, reverse=True)  # relaxed_order may be slightly off

    def get(self, frame_id: int) -> KeptFrame | None:
        with self._pool.connection() as conn:
            rows = conn.execute(f"SELECT {FRAME_COLUMNS} FROM frames WHERE id = %s", (frame_id,)).fetchall()
            frames = self._to_frames(conn, rows)
        return frames[0] if frames else None

    def image(self, frame_id: int) -> np.ndarray | None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT image_path FROM frames WHERE id = %s", (frame_id,)).fetchone()
        return self.images.load(row[0]) if row else None

    def delete_before(self, timestamp: float) -> int:
        """Deletes frames captured before `timestamp`, with their text, objects and image files."""
        with self._pool.connection() as conn:
            paths = [
                path
                for (path,) in conn.execute(
                    "DELETE FROM frames WHERE captured_at < to_timestamp(%s) RETURNING image_path", (timestamp,)
                )
            ]
        for path in paths:  # After the commit, so a failed delete never leaves rows without images
            self.images.delete(path)
        return len(paths)

    def count(self) -> int:
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) FROM frames").fetchone()[0]

    def add_qa(self, record: QARecord) -> QARecord:
        with self._pool.connection() as conn:
            (qa_id,) = conn.execute(
                "INSERT INTO qa_history (asked_at, question, language, answer, confidence, frame_ids, plan, "
                "rules_applied, timings, source) VALUES (to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (
                    record.asked_at,
                    record.question,
                    record.language,
                    record.answer,
                    record.confidence,
                    list(record.frame_ids),
                    Jsonb(record.plan) if record.plan is not None else None,
                    list(record.rules_applied),
                    Jsonb(record.timings),
                    record.source,
                ),
            ).fetchone()
        return replace(record, id=qa_id)

    def recent_qa(self, limit: int) -> list[QARecord]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT id, extract(epoch FROM asked_at)::float8, question, language, answer, confidence, frame_ids, "
                "plan, rules_applied, timings, source FROM qa_history ORDER BY asked_at DESC, id DESC LIMIT %s",
                (limit,),
            ).fetchall()
        return [
            QARecord(r[0], r[1], r[2], r[3], r[4], r[5], tuple(r[6]), r[7], tuple(r[8]), r[9], r[10]) for r in rows
        ]

    @staticmethod
    def _to_frames(conn, rows) -> list[KeptFrame]:
        ids = [row[0] for row in rows]
        texts: dict[int, list[TextItem]] = {i: [] for i in ids}
        objects: dict[int, list[DetectedObject]] = {i: [] for i in ids}
        if ids:
            for frame_id, text, confidence, language, box in conn.execute(
                "SELECT frame_id, text, confidence, language, box FROM frame_texts WHERE frame_id = ANY(%s) ORDER BY id",
                (ids,),
            ):
                texts[frame_id].append(TextItem(text, confidence, tuple(box), language))
            for frame_id, label, confidence, position, area, box in conn.execute(
                "SELECT frame_id, label, confidence, position, area, box FROM frame_objects "
                "WHERE frame_id = ANY(%s) ORDER BY id",
                (ids,),
            ):
                objects[frame_id].append(DetectedObject(label, confidence, tuple(box), position, area))

        frames = []
        for frame_id, timestamp, reason, enhancements, metrics, analyzed, ocr_ms, detect_ms in rows:
            analysis = (
                FrameAnalysis(tuple(texts[frame_id]), tuple(objects[frame_id]), ocr_ms, detect_ms) if analyzed else None
            )
            frames.append(
                KeptFrame(
                    frame_id, timestamp, None, metrics_from_json(metrics), Reason(reason), tuple(enhancements), analysis
                )
            )
        return frames
