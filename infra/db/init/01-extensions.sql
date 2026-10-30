-- Runs once, when the database volume is first created.

-- Vector similarity search for image/text embeddings (search by meaning)
CREATE EXTENSION IF NOT EXISTS vector;

-- Fuzzy text matching for OCR results (OCR text is often slightly wrong)
CREATE EXTENSION IF NOT EXISTS pg_trgm;
