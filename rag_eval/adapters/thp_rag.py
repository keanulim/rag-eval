"""Adapter for Dunk Bot (THP-RAG) — https://github.com/keanulim/thp-rag

THP-RAG's `query_rag(question)` isn't served over an API, so this adapter
imports it directly from a checkout of that repo. Set THP_RAG_PATH to that
checkout's directory, and make sure its dependencies (langchain, etc.) are
installed in the environment running rag-eval — e.g. run rag-eval with
THP-RAG's own venv python, or install THP-RAG in editable mode alongside it.
"""
import os
import sys
from pathlib import Path

from rag_eval.pipeline import RAGResponse


def load_pipeline():
    thp_rag_path = os.getenv("THP_RAG_PATH")
    if not thp_rag_path:
        raise RuntimeError(
            "THP_RAG_PATH is not set. Point it at your THP-RAG checkout, e.g.\n"
            "  export THP_RAG_PATH=/path/to/THP-RAG"
        )

    resolved = Path(thp_rag_path).expanduser().resolve()
    if not (resolved / "app.py").exists():
        raise RuntimeError(f"no app.py found at {resolved} — check THP_RAG_PATH")

    if str(resolved) not in sys.path:
        sys.path.insert(0, str(resolved))

    from dotenv import load_dotenv

    load_dotenv(dotenv_path=resolved / ".env")

    from app import query_rag  # THP-RAG's own module

    def pipeline(question: str) -> RAGResponse:
        result = query_rag(question)
        return {"answer": result["answer"], "context": result["context"]}

    return pipeline
