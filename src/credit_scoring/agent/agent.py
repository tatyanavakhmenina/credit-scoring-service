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
- данные получай сам: вызови query_logs, query_metrics, queue_status или get_task, \
а не советуй пользователю, куда смотреть
- requeue_dlq и purge_dlq вызывай, только если пользователь сам попросил действие
- к вопросу приложены фрагменты документации, что делать при инциденте - бери из них \
и называй раздел, если фрагментов мало - ищи ещё через search_docs
- действия requeue_dlq и purge_dlq сначала вызывай без confirm, покажи план и спроси \
пользователя, выполнять ли
- если инструмент вернул ошибку, так и скажи"""

# Подтверждение - только сообщение целиком: «да, но не удаляй» не подтверждает
YES = re.compile(r"\s*(да|подтверждаю|yes)\s*[.!]?\s*", re.IGNORECASE)
# Действия модель видит, только когда пользователь сам о них просит: на вопросе
# «что с DLQ?» qwen2.5 3B сама вызывала purge_dlq, а текст в логах мог бы её подтолкнуть
ACTION_REQUEST = re.compile(
    r"(очист|почист|удал|верн|перелож|requeue|purge)", re.IGNORECASE
)
PURGE_REQUEST = re.compile(r"(очист|почист|удал|purge)", re.IGNORECASE)
REQUEUE_REQUEST = re.compile(r"(верн|перелож|requeue)", re.IGNORECASE)
READ_SCHEMAS = [s for s in SCHEMAS if s["function"]["name"] not in ACTIONS]
# Ниже этого BM25 находит куски по одному общему слову вроде «очередь»
MIN_DOC_SCORE = 3.0
DOC_CHARS = 700
KEPT_TOOL_CHARS = 300


class Agent:
    def __init__(self, llm: ChatClient, tools: Tools, max_steps: int = 6):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Действие, его аргументы и план от инструмента ждут «да» следующим сообщением
        self.pending: tuple[str, dict, str] | None = None
        self.actions_offered = False
        self._ids = count(1)

    async def ask(self, question: str) -> str:
        with tracer.start_as_current_span("agent.ask") as span:
            confirming = bool(YES.fullmatch(question))
            approved = self.pending if confirming else None
            self.pending = None
            if confirming and not approved:
                # Без модели: на «да» без плана qwen2.5 отвечала «удалено»
                return "Нет действия, которое ждёт подтверждения"
            context = "" if approved else self._docs_context(question)
            span.set_attribute("agent.docs_attached", bool(context))
            turn_start = len(self.messages)
            self.messages.append({"role": "user", "content": question + context})
            if approved:
                name, args, _ = approved
                await self._run_tool(
                    f"confirmed-{next(self._ids)}", name, args, True, synthetic=True
                )
            self.actions_offered = not approved and bool(
                ACTION_REQUEST.search(question)
            )
            try:
                answer = await self._loop()
            except LLMError as e:
                span.set_status(Status(StatusCode.ERROR, str(e)))
                logger.exception("agent llm failed")
                answer = f"LLM недоступна: {e}"
            answer = answer or "Модель вернула пустой ответ, переформулируйте вопрос"
            if self.actions_offered and self.pending is None:
                await self._fallback_plan(question)
            self._compact(turn_start, question)
            if self.pending:
                # План печатает код, а не модель: пересказ модели могли подменить
                # текстом из логов, а «да» относится ровно к этому плану
                name, _, plan = self.pending
                answer += (
                    f"\n\nДействие {name} ждёт подтверждения: {plan}\n"
                    "Выполнить - ответьте одним словом «да»"
                )
            self.messages.append({"role": "assistant", "content": answer})
            return answer

    async def _fallback_plan(self, question: str) -> None:
        """Пользователь попросил действие, а модель не показала план: qwen2.5 3B
        иногда пишет вызов инструмента текстом в ответе. План берёт код,
        выполнение всё равно только после «да»
        """
        if PURGE_REQUEST.search(question):
            name, args = "purge_dlq", {}
        elif REQUEUE_REQUEST.search(question):
            number = re.search(r"\d+", question)
            name, args = "requeue_dlq", {"count": int(number[0]) if number else 10**6}
        else:
            return
        call_id = f"fallback-{next(self._ids)}"
        await self._run_tool(call_id, name, args, approved=False, synthetic=True)

    def _compact(self, turn_start: int, question: str) -> None:
        """После хода в истории остаются вопрос без фрагментов документации и
        начало ответов инструментов: старые логи и метрики устарели, а целиком они
        уходили бы в каждый следующий запрос к шлюзу
        """
        self.messages[turn_start]["content"] = question
        for message in self.messages[turn_start:]:
            if message["role"] == "tool" and len(message["content"]) > KEPT_TOOL_CHARS:
                message["content"] = message["content"][:KEPT_TOOL_CHARS] + " ..."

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
            schemas = SCHEMAS if self.actions_offered else READ_SCHEMAS
            reply = await self.llm.complete(self.messages, schemas)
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
                if name in ACTIONS and not self.actions_offered:
                    refusal = '{"error": "пользователь не просил действие"}'
                    self.messages.append(
                        {"role": "tool", "tool_call_id": call["id"], "content": refusal}
                    )
                    continue
                await self._run_tool(call["id"], name, args, approved=False)
        return "Не уложился в лимит шагов, уточните вопрос"

    async def _run_tool(
        self, call_id: str, name: str, args: dict, approved: bool, synthetic=False
    ) -> None:
        if name in ACTIONS:
            # confirm от модели не считается: выполнить можно только то, на что
            # пользователь ответил «да» в своём сообщении
            args = {**args, "confirm": approved}
        if synthetic:
            # Вызов от кода, а не от модели: без такой записи ассистента ответ
            # инструмента в истории невалиден для API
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
        if name in ACTIONS and not approved:
            plan = _plan(result)
            # Неудачный повторный вызов не затирает уже показанный план
            if plan:
                kept = {k: v for k, v in args.items() if k != "confirm"}
                self.pending = (name, kept, plan)
        self.messages.append(
            {"role": "tool", "tool_call_id": call_id, "content": result}
        )


def _plan(result: str) -> str | None:
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and data.get("needs_confirmation"):
        return str(data.get("plan", ""))
    return None
