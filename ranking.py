"""
retrieval/ranking.py

Simple re-ranking of retrieved chunks.

Combines:
    - vector similarity score (from pgvector cosine search)
    - refined_salience (if set by semantic layer)
    - initial_salience (fallback)

Final score = 0.7 * similarity + 0.3 * salience

Returns the top N chunks sorted by final score.
"""

import logging

logger = logging.getLogger("echomind.retrieval.ranking")

SIMILARITY_WEIGHT = 0.7
SALIENCE_WEIGHT   = 0.3
DEFAULT_TOP_N     = 5


def rank_chunks(chunks: list[dict], top_n: int = DEFAULT_TOP_N) -> list[dict]:
    """
    Re-rank chunks by combining similarity and salience scores.

    Args:
        chunks: List of chunk dicts from vector_search (must have 'similarity',
                'refined_salience', 'initial_salience' keys).
        top_n:  How many to keep after ranking.

    Returns:
        Sorted list (highest score first), trimmed to top_n.
    """
    if not chunks:
        return []

    for chunk in chunks:
        similarity = float(chunk.get("similarity") or 0.0)
        salience   = float(
            chunk.get("refined_salience")
            or chunk.get("initial_salience")
            or 0.0
        )
        chunk["_final_score"] = (
            SIMILARITY_WEIGHT * similarity + SALIENCE_WEIGHT * salience
        )

    ranked = sorted(chunks, key=lambda c: c["_final_score"], reverse=True)
    top    = ranked[:top_n]

    logger.info(
        "Ranking: kept %d/%d chunks  (top score=%.3f)",
        len(top), len(chunks), top[0]["_final_score"] if top else 0,
    )
    return top
