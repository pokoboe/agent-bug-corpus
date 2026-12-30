"""LLM access for the product synthesis layer (M1 / ADR-0015).

A tiny provider-agnostic interface so the pipeline (text_refinement / summary / entity
extraction) never hard-codes a backend. Default = a local Ollama server; an API backend
can be added behind the same `get_llm()` without touching the stages.
"""

from app.llm.client import LLMError, OllamaClient, get_llm

__all__ = ["LLMError", "OllamaClient", "get_llm"]
