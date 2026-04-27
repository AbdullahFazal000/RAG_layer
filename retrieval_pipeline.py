"""
retrieval/retrieval_pipeline.py

End-to-end retrieval pipeline.

query → embed → vector search → graph expand → rank → build context → LLM → answer

This is the single public entry point for the retrieval layer.
Import and call `ask(query)` from anywhere.
"""

import logging

from app.db.connection import get_connection, close_connection
from retrieval.vector_search   import vector_search
from retrieval.graph_expansion import expand_chunks
from retrieval.ranking         import rank_chunks
from retrieval.context_builder import build_context
from retrieval.rag_response    import generate_rag_response

logger = logging.getLogger("echomind.retrieval.pipeline")


def ask(query: str, top_k: int = 8, top_n: int = 5) -> dict:
    """
    Full retrieval pipeline: query → answer.

    Args:
        query:  User's natural language question.
        top_k:  How many chunks to retrieve from vector search.
        top_n:  How many to keep after re-ranking.

    Returns:
        dict:
            "query"      → original query
            "answer"     → LLM-generated answer
            "suggestion" → optional action suggestion (or None)
            "chunks"     → list of top-ranked chunks used
            "events"     → list of related events from graph
            "entities"   → list of related entities from graph
            "context"    → the full context string sent to LLM
    """
    logger.info("=== retrieval pipeline: %r ===", query[:80])
    conn = get_connection()

    try:
        # Step 1 — Vector similarity search
        raw_chunks = vector_search(conn, query, top_k=top_k)
        if not raw_chunks:
            logger.warning("No chunks found — returning empty answer")
            return {
                "query":      query,
                "answer":     "I couldn't find any relevant memory for that query.",
                "suggestion": None,
                "chunks":     [],
                "events":     [],
                "entities":   [],
                "context":    "",
            }

        # Step 2 — Graph expansion (1-hop)
        chunk_ids = [c["id"] for c in raw_chunks]
        graph     = expand_chunks(conn, chunk_ids)

        # Step 3 — Re-rank chunks
        ranked = rank_chunks(raw_chunks, top_n=top_n)

        # Step 4 — Build context
        context = build_context(ranked, graph)

        # Step 5 — RAG response
        result = generate_rag_response(conn, query, context)

        return {
            "query":      query,
            "answer":     result["answer"],
            "suggestion": result["suggestion"],
            "chunks":     ranked,
            "events":     graph.get("events", []),
            "entities":   graph.get("entities", []),
            "context":    context,
        }

    except Exception as e:
        logger.exception("Retrieval pipeline failed: %s", e)
        return {
            "query":      query,
            "answer":     f"Error during retrieval: {e}",
            "suggestion": None,
            "chunks":     [],
            "events":     [],
            "entities":   [],
            "context":    "",
        }
    finally:
        close_connection(conn)
