"""LLM client — local Ollama by default (M1 / ADR-0015).

`get_llm()` returns a cached client implementing a minimal async interface:
    await llm.generate(prompt, system=...) -> str
    await llm.chat([{role, content}, ...]) -> str
    await llm.available() -> bool

Backed by Ollama's HTTP API (`/api/generate`, `/api/chat`). Synthesis is batch (run after
transcription), so a single non-streaming call per request is fine. Swap the backend by
adding another class + branching in `get_llm()` on `settings.llm_provider`.
"""

from functools import lru_cache

import httpx

from app.core.config import get_settings


class LLMError(RuntimeError):
    """Raised when the LLM backend is unreachable or returns an error."""


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float,
        num_ctx: int,
        temperature: float,
        keep_alive: str = "10m",
    ):
        self._base = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_s
        self._opts = {"num_ctx": num_ctx, "temperature": temperature}
        # Positive keep_alive so the model stays resident across a job's many sequential
        # synthesis calls (NEVER 0 — that reloads weights per chunk; ADR-0016 §1).
        self._keep_alive = keep_alive

    async def available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                r = await c.get(f"{self._base}/api/tags")
                return r.status_code == 200
        except Exception:  # noqa: BLE001 — availability probe is best-effort
            return False

    async def generate(
        self, prompt: str, system: str | None = None, format: str | None = None, **options
    ) -> str:
        """One non-streaming completion. `format="json"` asks Ollama to constrain the
        output to valid JSON (entity extraction, M2) — the caller still validates."""
        body: dict = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {**self._opts, **options},
        }
        if system:
            body["system"] = system
        if format:
            body["format"] = format
        return (await self._post("/api/generate", body)).get("response", "").strip()

    async def chat(self, messages: list[dict], **options) -> str:
        body = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {**self._opts, **options},
        }
        data = await self._post("/api/chat", body)
        return (data.get("message") or {}).get("content", "").strip()

    async def unload(self) -> None:
        """Evict the model from (V)RAM now (empty prompt + keep_alive=0). Best-effort —
        used by the model-lifecycle to hand the GPU back to Whisper (ADR-0016 §1)."""
        try:
            await self._post(
                "/api/generate", {"model": self._model, "prompt": "", "keep_alive": 0}
            )
        except LLMError:
            pass

    async def _post(self, path: str, body: dict) -> dict:
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as c:
                r = await c.post(f"{self._base}{path}", json=body)
                r.raise_for_status()
                return r.json()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama {path} failed: {exc}") from exc


@lru_cache
def get_llm() -> OllamaClient:
    s = get_settings()
    if s.llm_provider != "ollama":
        raise LLMError(f"unknown llm_provider {s.llm_provider!r}")
    return OllamaClient(
        s.llm_base_url, s.llm_model, s.llm_timeout_s, s.llm_num_ctx, s.llm_temperature,
        keep_alive=s.llm_keep_alive,
    )
