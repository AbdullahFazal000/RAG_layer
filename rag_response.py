"""
retrieval/rag_response.py

RAG (Retrieval-Augmented Generation) response layer.

Takes:
    - user query
    - built context (from context_builder.py)

Calls an LLM and returns a natural language answer.

LLM priority:
    1. OpenAI GPT-4o-mini  (if OPENAI_API_KEY is set) — sharp, fast, cheap
    2. Ollama local model  (OLLAMA_MODEL env var, default: mistral:7b-instruct-q4_0)

Also handles optional action suggestion logging.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger("echomind.retrieval.rag")

# ── Prompt template ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are EchoMind, an AI memory assistant for a single user.
Your job is to answer questions about the user's past conversations,
meetings, emails, notes, and activities.

Rules:
- Answer ONLY from the provided context.
- If the context does not contain enough information, say so honestly.
- Be concise but complete.
- Refer to people by name when you know them.
- Do NOT make up details that are not in the context.
"""

USER_PROMPT_TEMPLATE = """\
CONTEXT FROM MEMORY:
{context}

USER QUESTION:
{query}

Answer the question based on the context above.
"""

# ── Action suggestion keywords ────────────────────────────────────────────────

_ACTION_KEYWORDS = {"task", "pending", "follow up", "deadline", "action", "todo", "remind"}


def _looks_like_action_query(query: str) -> bool:
    lower = query.lower()
    return any(kw in lower for kw in _ACTION_KEYWORDS)


# ── LLM callers ───────────────────────────────────────────────────────────────

def _call_openai(system: str, user: str) -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=0.3,
            max_tokens=800,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning("OpenAI chat failed: %s", e)
        return None


def _call_ollama(system: str, user: str) -> Optional[str]:
    import requests
    model = os.getenv("OLLAMA_MODEL", "mistral")
    try:
        payload = {
            "model": model,
            "messages": [
                {"role": "system",  "content": system},
                {"role": "user",    "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 800},
        }
        r = requests.post("http://localhost:11434/api/chat", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
    except Exception as e:
        logger.error("Ollama chat failed: %s", e)
        return None


def _call_llm(context: str, query: str) -> str:
    system = SYSTEM_PROMPT
    user   = USER_PROMPT_TEMPLATE.format(context=context, query=query)

    answer = _call_openai(system, user)
    if answer:
        logger.info("Answer generated via OpenAI")
        return answer

    logger.info("Falling back to Ollama for answer generation")
    answer = _call_ollama(system, user)
    if answer:
        return answer

    return "⚠️ Could not generate an answer — no LLM is available. Check OPENAI_API_KEY or ensure Ollama is running."


# ── Action suggestion (optional) ──────────────────────────────────────────────

def _suggest_action(conn, query: str, answer: str) -> Optional[str]:
    """
    If the query sounds task/action-related, ask the LLM to generate
    ONE simple action suggestion and log it to action_history (if table exists).
    """
    if not _looks_like_action_query(query):
        return None

    try:
        suggestion_prompt = (
            f"Based on this question: '{query}'\n"
            f"And this answer: '{answer[:400]}'\n\n"
            "Generate ONE short, actionable next step (max 1 sentence)."
        )
        suggestion = _call_openai(SYSTEM_PROMPT, suggestion_prompt) or _call_ollama(SYSTEM_PROMPT, suggestion_prompt)

        if suggestion:
            _log_action(conn, query, suggestion)
        return suggestion
    except Exception as e:
        logger.warning("Action suggestion failed: %s", e)
        return None


def _log_action(conn, query: str, suggestion: str) -> None:
    """Write action suggestion to action_history table if it exists."""
    cur = conn.cursor()
    try:
        # Check if table exists first
        cur.execute("""
            SELECT 1 FROM information_schema.tables
            WHERE  table_schema = 'public' AND table_name = 'action_history'
        """)
        if not cur.fetchone():
            return

        cur.execute(
            """
            INSERT INTO action_history (query, suggestion, created_at)
            VALUES (%s, %s, NOW())
            """,
            (query, suggestion),
        )
        conn.commit()
        logger.info("Action suggestion logged to action_history")
    except Exception as e:
        conn.rollback()
        logger.warning("Failed to log action: %s", e)
    finally:
        cur.close()


# ── Public entry point ────────────────────────────────────────────────────────

def generate_rag_response(conn, query: str, context: str) -> dict:
    """
    Generate a RAG response given a user query and pre-built context.

    Args:
        conn:    Active psycopg2 connection (used for optional action logging).
        query:   User's natural language question.
        context: Structured context string from context_builder.build_context().

    Returns:
        dict with keys:
            "answer"     → str: LLM-generated answer
            "suggestion" → str or None: optional action suggestion
    """
    logger.info("Generating RAG response for query: %r", query[:80])

    answer = _call_llm(context, query)
    suggestion = _suggest_action(conn, query, answer)

    return {
        "answer":     answer,
        "suggestion": suggestion,
    }
