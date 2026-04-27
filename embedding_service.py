"""
Embedding Service — Preprocessing Layer

Purpose:
    Convert cleaned text content into a dense vector embedding for
    semantic search and similarity operations in the retrieval layer.

Input:
    content (str): Cleaned text from memory_chunks.content.

Output:
    embedding (list[float]): Dense 1536-dim vector. Returns None on failure.

Model priority:
    1. OpenAI text-embedding-3-small  (requires OPENAI_API_KEY in .env)
    2. sentence-transformers all-MiniLM-L6-v2  (local, padded to 1536)

The DB column is VECTOR(1536), so both paths produce 1536-dim output.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger("echomind.preprocessing.embedding")

# ── dimension the DB column was created with ──────────────────────────────────
TARGET_DIM = 1536


# ── helpers ───────────────────────────────────────────────────────────────────

def _embed_openai(content: str) -> Optional[list[float]]:
    """Call OpenAI embeddings API. Returns None if key is missing or call fails."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=content[:8191],   # model hard limit
        )
        return response.data[0].embedding   # already 1536-dim
    except Exception as e:
        logger.warning("OpenAI embedding failed: %s", e)
        return None


def _embed_local(content: str) -> Optional[list[float]]:
    """Use sentence-transformers (no API key needed). Pads output to 1536 dims."""
    try:
        from sentence_transformers import SentenceTransformer
        model = _get_local_model()
        vec = model.encode(content, normalize_embeddings=True).tolist()
        # Pad or truncate to TARGET_DIM so pgvector accepts it
        if len(vec) < TARGET_DIM:
            vec = vec + [0.0] * (TARGET_DIM - len(vec))
        else:
            vec = vec[:TARGET_DIM]
        return vec
    except Exception as e:
        logger.error("Local embedding failed: %s", e)
        return None


_local_model = None

def _get_local_model():
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading sentence-transformers model (first call)...")
        _local_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _local_model


# ── public API ────────────────────────────────────────────────────────────────

def generate_embedding(content: str) -> Optional[list[float]]:
    """
    Generate a 1536-dim vector embedding for a cleaned content string.

    Tries OpenAI first (if OPENAI_API_KEY is set), then falls back to
    a local sentence-transformers model (padded to 1536 dims).

    Args:
        content: Cleaned text (memory_chunks.content).

    Returns:
        Dense float vector (length 1536), or None if all attempts fail.
    """
    if not content or not content.strip():
        logger.warning("generate_embedding called with empty content — skipping")
        return None

    # Try OpenAI first
    vec = _embed_openai(content)
    if vec is not None:
        logger.debug("Embedding generated via OpenAI (%d dims)", len(vec))
        return vec

    # Fall back to local model
    logger.info("Falling back to local sentence-transformers model")
    vec = _embed_local(content)
    if vec is not None:
        logger.debug("Embedding generated via local model (%d dims)", len(vec))
    return vec