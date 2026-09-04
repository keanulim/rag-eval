"""The interface every RAG pipeline under test must satisfy, plus a small
registry so `auditor.py` can load any adapter by name instead of importing
one hardcoded system.
"""
import importlib
from typing import Protocol, TypedDict


class RAGResponse(TypedDict):
    answer: str
    context: list[str]


class RAGPipeline(Protocol):
    def __call__(self, question: str) -> RAGResponse: ...


# name -> "module.path:factory_function". The factory takes no arguments and
# returns a RAGPipeline (a callable question -> RAGResponse). Register new
# adapters here.
_ADAPTERS: dict[str, str] = {
    "thp_rag": "rag_eval.adapters.thp_rag:load_pipeline",
}


def load_pipeline(name: str) -> RAGPipeline:
    if name not in _ADAPTERS:
        available = ", ".join(sorted(_ADAPTERS)) or "none registered"
        raise ValueError(f"unknown pipeline adapter '{name}' (available: {available})")

    module_path, _, factory_name = _ADAPTERS[name].partition(":")
    module = importlib.import_module(module_path)
    factory = getattr(module, factory_name)
    return factory()
