"""Клиент OpenAI-совместимого /chat/completions: шлюз курса, Ollama, vLLM

Без SDK: один POST через httpx, который уже есть в зависимостях
"""

import httpx
from opentelemetry import trace

from credit_scoring.config import Settings

tracer = trace.get_tracer(__name__)


class LLMError(Exception):
    pass


class ChatClient:
    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None):
        self.settings = settings
        self.http = http or httpx.AsyncClient(timeout=settings.llm_timeout_seconds)

    async def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        s = self.settings
        headers = {"Authorization": f"Bearer {s.llm_api_key}"} if s.llm_api_key else {}
        with tracer.start_as_current_span("llm.chat") as span:
            span.set_attribute("gen_ai.request.model", s.llm_model)
            try:
                r = await self.http.post(
                    f"{s.llm_base_url.rstrip('/')}/chat/completions",
                    headers=headers,
                    json={
                        "model": s.llm_model,
                        "messages": messages,
                        "tools": tools,
                        "temperature": 0,
                        # Маленькая модель при temperature 0 может зациклиться и
                        # генерировать до таймаута, занимая очередь Ollama
                        "max_tokens": s.llm_max_tokens,
                    },
                )
            except httpx.HTTPError as e:
                raise LLMError(f"{type(e).__name__}: {e}") from e
            if r.status_code >= 400:
                # Текст ошибки шлюза полезнее кода: лимит, неверный ключ, нет модели
                raise LLMError(f"{r.status_code}: {r.text[:300]}")
            data = r.json()
            usage = data.get("usage") or {}
            span.set_attribute(
                "gen_ai.usage.input_tokens", usage.get("prompt_tokens", 0)
            )
            span.set_attribute(
                "gen_ai.usage.output_tokens", usage.get("completion_tokens", 0)
            )
            return data["choices"][0]["message"]
