"""LLM client — local Ollama by default (M1 / ADR-0015).

`get_llm()` returns a cached client implementing a minimal async interface:
    await llm.generate(prompt, system=...) -> str
    await llm.chat([{role, content}, ...]) -> str
    await llm.available() -> bool

Backed by Ollama's HTTP API (`/api/generate`, `/api/chat`). Synthesis is batch (run after
transcription), so a single non-streaming call per request is fine. Swap the backend by
adding another class + branching in `get_llm()` on `settings.llm_provider`.
"""

import asyncio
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
        retry_attempts: int = 3,
        retry_base_s: float = 1.0,
        retry_cap_s: float = 15.0,
    ):
        self._base = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_s
        self._opts = {"num_ctx": num_ctx, "temperature": temperature}
        # Positive keep_alive so the model stays resident across a job's many sequential
        # synthesis calls (NEVER 0 — that reloads weights per chunk; ADR-0016 §1).
        self._keep_alive = keep_alive
        # Retry transient Ollama failures (connection drops mid-generation on the 6 GB GPU, or a
        # 5xx while the runner is (re)loading) with exponential backoff — ADR-0033, mirrors the
        # ADR-0032 worker-I/O retry. Generation is non-streaming so a dropped call yielded no
        # output and is safe to repeat.
        self._retry_attempts = retry_attempts
        self._retry_base_s = retry_base_s
        self._retry_cap_s = retry_cap_s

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
        attempts = max(1, self._retry_attempts)
        last: Exception | None = None
        for i in range(attempts):
            try:
                async with httpx.AsyncClient(timeout=self._timeout) as c:
                    r = await c.post(f"{self._base}{path}", json=body)
                    r.raise_for_status()
                    return r.json()
            except httpx.HTTPStatusError as exc:
                last = exc
                # Retry only transient server errors (5xx — runner (re)loading / momentary OOM);
                # a 4xx is our bug and must surface immediately.
                code = exc.response.status_code if exc.response is not None else 0
                if not (500 <= code < 600) or i == attempts - 1:
                    break
            except httpx.HTTPError as exc:  # TransportError &c — connection drop / timeout
                last = exc
                if i == attempts - 1:
                    break
            # Each retry is visible in the log: repeated ReadTimeout retries are the
            # signature of a CPU-offloaded model (GPU contention), and silently retrying
            # a 600 s timeout x3 turns one slow chunk into a 30-minute mystery.
            print(f"LLM retry {i + 1}/{attempts - 1} after {type(last).__name__}: {last}")
            await asyncio.sleep(min(self._retry_base_s * (2 ** i), self._retry_cap_s))
        # Include the exception TYPE — an httpx ReadError stringifies to "", which made the old
        # message a useless "Ollama /api/generate failed: " (the 2026-06-29 mystery).
        raise LLMError(f"Ollama {path} failed: {type(last).__name__}: {last}") from last


@lru_cache
def get_llm() -> OllamaClient:
    s = get_settings()
    if s.llm_provider != "ollama":
        raise LLMError(f"unknown llm_provider {s.llm_provider!r}")
    return OllamaClient(
        s.llm_base_url, s.llm_model, s.llm_timeout_s, s.llm_num_ctx, s.llm_temperature,
        keep_alive=s.llm_keep_alive,
        retry_attempts=s.llm_retry_attempts,
        retry_base_s=s.llm_retry_base_s,
        retry_cap_s=s.llm_retry_cap_s,
    )
