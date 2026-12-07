-- Everything the pgvector store and its manifest keep (design 8). Safe to run again.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGINT GENERATED ALWAYS AS IDENTITY,  -- the order chunks were (last) stored
    index_name   TEXT    NOT NULL,                     -- collection@index_version
    chunk_id     TEXT    NOT NULL,
    doc_id       TEXT    NOT NULL,
    text         TEXT    NOT NULL,
    embed_text   TEXT    NOT NULL,
    start_off    INTEGER NOT NULL,
    end_off      INTEGER NOT NULL,
    heading_path JSONB   NOT NULL,
    metadata     JSONB   NOT NULL,
    -- no fixed dimension: indexes of different embedders share the table. Each index gets its own
    -- HNSW index over its rows, created at its first save.
    embedding    vector  NOT NULL,
    PRIMARY KEY (index_name, chunk_id)
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (index_name, doc_id);

CREATE TABLE IF NOT EXISTS index_meta (
    index_name  TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL                          -- the embedder the index was built with
);

CREATE TABLE IF NOT EXISTS generations (
    index_name TEXT PRIMARY KEY,
    generation BIGINT NOT NULL                         -- saves that changed the index
);

CREATE TABLE IF NOT EXISTS manifest (
    index_name  TEXT    NOT NULL,
    doc_id      TEXT    NOT NULL,
    source      TEXT    NOT NULL,
    file_id     TEXT    NOT NULL,
    fingerprint TEXT    NOT NULL,
    named       BOOLEAN NOT NULL,
    PRIMARY KEY (index_name, doc_id)
);
