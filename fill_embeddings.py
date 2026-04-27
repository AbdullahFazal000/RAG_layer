"""
fill_embeddings.py — One-time Embedding Generation Script

Purpose:
    Read every memory_chunks row where:
        content IS NOT NULL
        AND embedding IS NULL
    Generate an embedding for each and write it back to the DB.

This is a one-time (or on-demand) script, NOT a streaming pipeline.
Safe to run multiple times — already-embedded rows are skipped.

Run from backend/:
    python -m retrieval.fill_embeddings

Prerequisites:
    - conda activate mp
    - .env has DB credentials
    - Either OPENAI_API_KEY set, or sentence-transformers installed:
          pip install sentence-transformers
"""

import logging
import sys
import os
import time

# Allow running from repo root or backend/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("echomind.fill_embeddings")

from app.db.connection import get_connection, close_connection
from app.preprocessing.services.embedding.embedding_service import generate_embedding


def _fetch_unembedded(conn) -> list[dict]:
    """Return all chunks that have cleaned content but no embedding yet."""
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT id, content
            FROM   memory_chunks
            WHERE  content   IS NOT NULL
              AND  content   != ''
              AND  embedding IS NULL
            ORDER BY created_at
        """)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]
    finally:
        cur.close()


def _save_embedding(conn, chunk_id: str, embedding: list[float]) -> None:
    """Write the embedding vector back to the DB using pgvector cast."""
    cur = conn.cursor()
    try:
        # pgvector expects a Python list; psycopg2 serialises it fine
        cur.execute(
            "UPDATE memory_chunks SET embedding = %s::vector WHERE id = %s",
            (embedding, chunk_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()


def run_fill_embeddings() -> None:
    logger.info("=== fill_embeddings started ===")
    conn = get_connection()

    try:
        rows = _fetch_unembedded(conn)
        total = len(rows)
        logger.info("Found %d chunks to embed", total)

        if total == 0:
            logger.info("Nothing to do — all chunks already embedded.")
            return

        ok = fail = 0
        t0 = time.monotonic()

        for i, row in enumerate(rows, 1):
            chunk_id = row["id"]
            content  = row["content"]

            try:
                embedding = generate_embedding(content)
                if embedding is None:
                    logger.warning("[%d/%d] Embedding returned None — skipping chunk_id=%s",
                                   i, total, chunk_id)
                    fail += 1
                    continue

                _save_embedding(conn, chunk_id, embedding)
                logger.info("[%d/%d] Embedded chunk_id=%s", i, total, chunk_id)
                ok += 1

            except Exception as e:
                logger.error("[%d/%d] FAILED chunk_id=%s: %s", i, total, chunk_id, e)
                fail += 1

        elapsed = time.monotonic() - t0
        logger.info("=== fill_embeddings done: %d ok, %d failed (%.1fs) ===",
                    ok, fail, elapsed)

    finally:
        close_connection(conn)


if __name__ == "__main__":
    run_fill_embeddings()
