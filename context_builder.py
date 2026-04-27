"""
retrieval/context_builder.py

Assembles retrieved chunks and graph expansion results into a clean,
structured text block ready to be inserted into the LLM prompt.

Output format:

    --- RELEVANT EVENTS ---
    [Event Title] (date)
      Summary: ...

    --- RELEVANT CONVERSATIONS / NOTES ---
    [1] (source · timestamp)
    content...

    --- PEOPLE & ENTITIES MENTIONED ---
    Person: Amaan, Abdullah  |  Organization: EchoMind
"""

import logging
from datetime import datetime

logger = logging.getLogger("echomind.retrieval.context")

MAX_CHUNK_CHARS = 600   # truncate very long chunks in the context block


def _fmt_timestamp(ts) -> str:
    if ts is None:
        return "unknown date"
    if isinstance(ts, datetime):
        return ts.strftime("%d %b %Y %H:%M")
    return str(ts)


def _fmt_event(event: dict) -> str:
    title   = event.get("title") or "Untitled event"
    summary = event.get("summary") or ""
    date = _fmt_timestamp(event.get("start_time"))
    parts   = [f"• {title} ({date})"]
    if summary:
        # Indent summary under the title
        for line in summary.strip().splitlines():
            parts.append(f"    {line}")
    return "\n".join(parts)


def _fmt_chunk(idx: int, chunk: dict) -> str:
    content   = (chunk.get("content") or "").strip()
    if len(content) > MAX_CHUNK_CHARS:
        content = content[:MAX_CHUNK_CHARS] + "…"

    metadata  = chunk.get("metadata") or {}
    source    = metadata.get("source_type") or metadata.get("chat_id") or "unknown source"
    timestamp = _fmt_timestamp(chunk.get("timestamp"))
    score     = chunk.get("_final_score", 0)

    header = f"[{idx}] {source} · {timestamp}  (score: {score:.2f})"
    return f"{header}\n{content}"


def _group_entities(entities: list[dict]) -> str:
    """Group entities by type: Person: A, B | Organization: X"""
    groups: dict[str, list[str]] = {}
    for ent in entities:
        etype = (ent.get("entity_type") or "Other").capitalize()
        groups.setdefault(etype, []).append(ent.get("name") or "?")
    return "  |  ".join(f"{k}: {', '.join(v)}" for k, v in groups.items())


def build_context(ranked_chunks: list[dict], graph: dict) -> str:
    """
    Build a structured context string from ranked chunks and graph expansion.

    Args:
        ranked_chunks: Output of ranking.rank_chunks()
        graph:         Output of graph_expansion.expand_chunks()
                       {"events": [...], "entities": [...]}

    Returns:
        Multi-line context string ready for the LLM prompt.
    """
    sections: list[str] = []

    # ── Events ────────────────────────────────────────────────────────────────
    events = graph.get("events") or []
    if events:
        lines = ["--- RELEVANT EVENTS ---"]
        lines.extend(_fmt_event(e) for e in events)
        sections.append("\n".join(lines))

    # ── Chunks ────────────────────────────────────────────────────────────────
    if ranked_chunks:
        lines = ["--- RELEVANT CONVERSATIONS / NOTES ---"]
        for i, chunk in enumerate(ranked_chunks, 1):
            lines.append(_fmt_chunk(i, chunk))
        sections.append("\n\n".join(lines))

    # ── Entities ──────────────────────────────────────────────────────────────
    entities = graph.get("entities") or []
    if entities:
        sections.append(f"--- PEOPLE & ENTITIES MENTIONED ---\n{_group_entities(entities)}")

    if not sections:
        return "(No relevant memory found)"

    context = "\n\n".join(sections)
    logger.info("Context built: %d chars", len(context))
    return context
