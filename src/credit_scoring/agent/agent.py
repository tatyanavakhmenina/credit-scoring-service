"""Ops-агент конвейера: отвечает на вопросы по логам, метрикам и документации и
выполняет действия с DLQ только после явного «да» пользователя
"""

import json
import logging
import re
from itertools import count

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from credit_scoring.agent.llm import ChatClient, LLMError
from credit_scoring.agent.tools import ACTIONS, SCHEMAS, Tools

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

SYSTEM_PROMPT = """Ты дежурный инженер сервиса кредитного скоринга
Конвейер: источник и POST /api/v1/tasks -> RabbitMQ (очередь scoring.tasks с лимитом, \
DLQ scoring.tasks.dlq) -> воркеры FastStream с моделью из MLflow -> PostgreSQL
Логи в VictoriaLogs, метрики в Prometheus, трейсы в Jaeger

Правила
- отвечай по-русски, коротко, с числами из инструментов
- факты о системе бери только из инструментов, не придумывай
- к вопросу приложены фрагменты документации, что делать при инциденте - бери из них \
и называй раздел, если фрагментов мало - ищи ещё через search_docs
- действия requeue_dlq и purge_dlq сначала вызывай без confirm, покажи план и спроси \
пользователя, выполнять ли
- если инструмент вернул ошибку, так и скажи"""

YES = re.compile(r"^\s*(да|подтверждаю|выполняй|давай|yes|ok|ок)\b", re.IGNORECASE)
# Ниже этого BM25 находит куски по одному общему слову вроде «очередь»
MIN_DOC_SCORE = 3.0
DOC_CHARS = 700


class Agent:
    def __init__(self, llm: ChatClient, tools: Tools, max_steps: int = 6):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        # План действия, который агент показал и ждёт «да» в следующем сообщении
        self.pending: tuple[str, dict] | None = None
        self._ids = count(1)

    async def ask(self, question: str) -> str:
        with tracer.start_as_current_span("agent.ask") as span:
            approved, self.pending = self.pending if YES.match(question) else None, None
            context = "" if approved else self._docs_context(question)
            span.set_attribute("agent.docs_attached", bool(context))
            self.messages.append({"role": "user", "content": question + context})
            if approved:
                name, args = approved
                await self._run_tool(f"confirmed-{next(self._ids)}", name, args, True)
            try:
                answer = await self._loop()
            except LLMError as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                logger.exception("agent llm failed")
                answer = f"LLM недоступна: {e}"
            self.messages.append({"role": "assistant", "content": answer})
            return answer

    def _docs_context(self, question: str) -> str:
        """RAG на каждый вопрос, а не только по вызову search_docs: маленькие модели
        часто отвечают от себя и инструмент поиска не вызывают
        """
        hits = self.tools.docs.search(question, k=3)
        parts = [
            f"[{c.source} / {c.heading}]\n{c.text[:DOC_CHARS]}"
            for score, c in hits
            if score >= MIN_DOC_SCORE
        ]
        if not parts:
            return ""
        header = "\n\nФрагменты документации, могут не относиться к вопросу:\n\n"
        return header + "\n\n".join(parts)

    async def _loop(self) -> str:
        for _ in range(self.max_steps):
            reply = await self.llm.complete(self.messages, SCHEMAS)
            calls = reply.get("tool_calls") or []
            if not calls:
                return reply.get("content") or ""
            self.messages.append(
                {
                    "role": "assistant",
                    "content": reply.get("content"),
                    "tool_calls": calls,
                }
            )
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                await self._run_tool(call["id"], name, args, approved=False)
        return "Не уложился в лимит шагов, уточните вопрос"

    async def _run_tool(
        self, call_id: str, name: str, args: dict, approved: bool
    ) -> None:
        if name in ACTIONS:
            # confirm от модели не считается: выполнить можно только то, на что
            # пользователь ответил «да» в своём сообщении
            args = {**args, "confirm": approved}
        if approved:
            # Синтетический вызов, чтобы история оставалась валидной для API
            self.messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            )
        with tracer.start_as_current_span("agent.tool") as span:
            span.set_attribute("agent.tool", name)
            span.set_attribute("agent.tool.approved", approved)
            result = await self.tools.call(name, args)
        logger.info("agent tool", extra={"tool": name, "approved": approved})
        if name in ACTIONS and '"needs_confirmation": true' in result:
            self.pending = (name, {k: v for k, v in args.items() if k != "confirm"})
        self.messages.append(
            {"role": "tool", "tool_call_id": call_id, "content": result}
        )
