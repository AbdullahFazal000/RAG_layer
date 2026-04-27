"""
run_query.py — EchoMind Interactive Demo

Usage (run from backend/):
    python run_query.py
    python run_query.py "What did Amaan and Abdullah decide about EchoMind?"

Steps shown:
    query → vector search → graph expand → rank → context → LLM answer

Run once before querying:
    python -m retrieval.fill_embeddings
"""

import sys
import os
import logging

# Path bootstrap — run from backend/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

logging.basicConfig(
    level=logging.WARNING,      # keep noisy logs quiet during demo
    format="%(levelname)-8s %(name)s — %(message)s",
)
# Show pipeline steps at INFO level
logging.getLogger("echomind.retrieval").setLevel(logging.INFO)

from retrieval.retrieval_pipeline import ask


DEMO_QUERIES = [
    "What did Amaan and Abdullah decide about EchoMind?",
    "What tasks are pending?",
    "What meetings are coming up?",
    "Summarise recent WhatsApp conversations.",
]

DIVIDER = "─" * 60


def _print_result(result: dict) -> None:
    print(f"\n{DIVIDER}")
    print(f"QUERY:  {result['query']}")
    print(DIVIDER)

    # Answer
    print("\n📖 ANSWER:\n")
    print(result["answer"])

    # Action suggestion
    if result.get("suggestion"):
        print(f"\n💡 SUGGESTED ACTION:\n  {result['suggestion']}")

    # What was retrieved (debug-friendly summary)
    chunks   = result.get("chunks", [])
    events   = result.get("events", [])
    entities = result.get("entities", [])

    print(f"\n📊 RETRIEVAL SUMMARY:")
    print(f"  Memory chunks used : {len(chunks)}")
    print(f"  Related events     : {len(events)}")
    print(f"  Related entities   : {len(entities)}")

    if chunks:
        print("\n  Top chunks (score | preview):")
        for c in chunks[:3]:
            score   = c.get("_final_score", 0)
            preview = (c.get("content") or "")[:80].replace("\n", " ")
            print(f"    {score:.3f} | {preview}…")

    if events:
        print("\n  Events:")
        for e in events[:3]:
            print(f"    • {e.get('title', '?')}")

    if entities:
        names = [e.get("name", "?") for e in entities[:6]]
        print(f"\n  Entities: {', '.join(names)}")

    print(f"\n{DIVIDER}\n")


def main():
    # If a query was passed as a CLI argument, use it; otherwise run demos
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        result = ask(query)
        _print_result(result)
    else:
        print("\n🧠 EchoMind — Demo Mode")
        print("Running sample queries. Pass your own: python run_query.py \"your question\"\n")
        for query in DEMO_QUERIES:
            result = ask(query)
            _print_result(result)


if __name__ == "__main__":
    main()
