"""
retrieval/graph_expansion.py

1-hop graph expansion for retrieved memory chunks.

For each chunk:
    chunk → event_memory_links → events → entity_event_links → entities

Returns additional context (events + entities) to enrich the RAG prompt.

Design:
    - Purely additive — does NOT remove or re-rank the original chunks.
    - Gracefully handles missing tables (tables may not exist yet in all envs).
    - 1 hop only, no recursion.
"""

import logging
from typing import Optional

logger = logging.getLogger("echomind.retrieval.graph")


def _tables_exist(conn) -> bool:
    """Check whether the semantic layer tables are present."""
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT COUNT(*)
            FROM   information_schema.tables
            WHERE  table_schema = 'public'
              AND  table_name   IN ('events', 'entities', 'event_memory_links', 'entity_event_links')
        """)
        count = cur.fetchone()[0]
        return count == 4
    except Exception:
        return False
    finally:
        cur.close()


def expand_chunks(conn, chunk_ids: list[str]) -> dict:
    """
    Perform 1-hop graph expansion from a list of memory chunk IDs.

    Args:
        conn:       Active psycopg2 connection.
        chunk_ids:  List of memory_chunk UUIDs from vector search.

    Returns:
        dict with keys:
            "events"   → list of event dicts  {id, title, summary, event_date}
            "entities" → list of entity dicts {id, name, entity_type}
        Empty lists if semantic tables don't exist or no links found.
    """
    if not chunk_ids:
        return {"events": [], "entities": []}

    if not _tables_exist(conn):
        logger.info("Semantic tables not found — skipping graph expansion")
        return {"events": [], "entities": []}

    cur = conn.cursor()
    try:
        # Step 1: chunk_ids → events (via event_memory_links)
        cur.execute(
            """
            SELECT DISTINCT
                e.id,
                e.title,
                e.summary,
                e.start_time
            FROM  event_memory_links eml
            JOIN  events e ON e.id = eml.event_id
            WHERE eml.memory_chunk_id = ANY(%s::uuid[])
            ORDER BY e.start_time DESC NULLS LAST
            LIMIT 10
            """,
            (chunk_ids,),
        )
        event_cols = [d[0] for d in cur.description]
        events = [dict(zip(event_cols, row)) for row in cur.fetchall()]
        logger.info("Graph expansion: found %d related events", len(events))

        if not events:
            return {"events": [], "entities": []}

        # Step 2: events → entities (via entity_event_links)
        event_ids = [e["id"] for e in events]
        cur.execute(
            """
            SELECT DISTINCT
                ent.id,
                ent.name,
                ent.entity_type
            FROM  entity_event_links eel
            JOIN  entities ent ON ent.id = eel.entity_id
            WHERE eel.event_id = ANY(%s::uuid[])
            ORDER BY ent.name
            LIMIT 15
            """,
            (event_ids,),
        )
        entity_cols = [d[0] for d in cur.description]
        entities = [dict(zip(entity_cols, row)) for row in cur.fetchall()]
        logger.info("Graph expansion: found %d related entities", len(entities))

        return {"events": events, "entities": entities}

    except Exception as e:
        logger.error("Graph expansion failed: %s", e)
        return {"events": [], "entities": []}
    finally:
        cur.close()
