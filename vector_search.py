"""
retrieval/vector_search.py

Given a query string:
    1. Embed the query using the same model as fill_embeddings.py
    2. Run a pgvector cosine-similarity search on memory_chunks.embedding
    3. Return the top-K chunks with their similarity scores

Returns a list of dicts, each with:
    id, content, initial_salience, refined_salience, similarity, metadata, timestamp
"""

import logging
from typing import Optional

logger = logging.getLogger("echomind.retrieval.vector")

TOP_K = 8   # default number of chunks to retrieve


def embed_query(query: str) -> Optional[list[float]]:
    """Embed a user query using the same embedding service as fill_embeddings."""
    from app.preprocessing.services.embedding.embedding_service import generate_embedding
    return generate_embedding(query)


def vector_search(conn, query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Perform cosine-similarity search against memory_chunks.embedding.

    Args:
        conn:   Active psycopg2 connection.
        query:  Raw user query string.
        top_k:  Number of chunks to return.

    Returns:
        List of chunk dicts sorted by similarity (highest first).
        Empty list if no embeddings exist or query embedding fails.
    """
    query_vec = embed_query(query)
    if query_vec is None:
        logger.error("Failed to embed query — cannot do vector search")
        return []

    cur = conn.cursor()
    try:
        # pgvector operator <=> = cosine distance; 1 - distance = similarity
        cur.execute(
            """
            SELECT
                id,
                content,
                initial_salience,
                refined_salience,
                metadata,
                timestamp,
                1 - (embedding <=> %s::vector) AS similarity
            FROM  memory_chunks
            WHERE embedding IS NOT NULL
              AND content   IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (query_vec, query_vec, top_k),
        )
        cols = [d[0] for d in cur.description]
        rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        logger.info("Vector search returned %d chunks for query: %r", len(rows), query[:60])
        return rows
    except Exception as e:
        logger.error("Vector search failed: %s", e)
        return []
    finally:
        cur.close()
