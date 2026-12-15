"""Инструменты агента: логи, метрики, очереди, задачи, документация и два действия с DLQ

Каждый инструмент возвращает короткий JSON: у маленькой модели контекст несколько тысяч
токенов, сырой ответ VictoriaLogs на 50 записей его забил бы
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import UUID

import asyncpg
import httpx

from credit_scoring.agent.rag import DocsIndex
from credit_scoring.broker import dlq
from credit_scoring.config import Settings
from credit_scoring.database import get_task

logger = logging.getLogger(__name__)

MAX_RESULT_CHARS = 3000
LOG_FIELDS = ("_time", "service", "level", "_msg", "task_id", "trace_id", "exception")
VHOST = quote("/", safe="")


def _short(data: Any) -> str:
    text = json.dumps(data, ensure_ascii=False, default=str)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + " ...обрезано"
    return text


def _schema(name: str, description: str, properties: dict, required=()) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
            },
        },
    }


CONFIRM = {
    "type": "boolean",
    "description": "true только если пользователь явно подтвердил действие",
}

SCHEMAS = [
    _schema(
        "search_docs",
        "Поиск по документации проекта (README, runbook): как устроен конвейер, "
        "что делать при инциденте, какие метрики и запросы есть",
        {"query": {"type": "string", "description": "что искать, своими словами"}},
        ["query"],
    ),
    _schema(
        "query_logs",
        "Логи всех сервисов из VictoriaLogs на языке LogsQL, свежие сверху. "
        'Примеры: level:=ERROR, service:=worker, task_id:="<uuid>", "moved to DLQ"',
        {
            "query": {"type": "string", "description": "фильтр LogsQL"},
            "minutes": {
                "type": "integer",
                "description": "за сколько минут, по умолчанию 15",
            },
            "limit": {
                "type": "integer",
                "description": "сколько записей, по умолчанию 20",
            },
        },
        ["query"],
    ),
    _schema(
        "query_metrics",
        "Мгновенный PromQL-запрос к Prometheus. Ряды: api_tasks_total{result}, "
        "source_published_total, source_broker_rejections_total, "
        "worker_tasks_total{result=ok|error|dlq}, "
        "worker_inference_duration_seconds_bucket, worker_task_latency_seconds_bucket, "
        "rabbitmq_detailed_queue_messages{queue}",
        {"promql": {"type": "string"}},
        ["promql"],
    ),
    _schema(
        "queue_status",
        "Глубина рабочей очереди и DLQ: сообщения, неподтверждённые, "
        "лимит x-max-length, потребители",
        {},
    ),
    _schema(
        "get_task",
        "Статус задачи скоринга из БД по task_id",
        {"task_id": {"type": "string"}},
        ["task_id"],
    ),
    _schema(
        "requeue_dlq",
        "Действие: вернуть сообщения из DLQ в рабочую очередь после исправления "
        "причины. Без confirm=true только показывает, что будет сделано",
        {
            "count": {"type": "integer", "description": "сколько сообщений"},
            "confirm": CONFIRM,
        },
        ["count"],
    ),
    _schema(
        "purge_dlq",
        "Действие: удалить все сообщения из DLQ. Без confirm=true только показывает, "
        "сколько сообщений будет удалено",
        {"confirm": CONFIRM},
    ),
]

ACTIONS = {"requeue_dlq", "purge_dlq"}


@dataclass
class Tools:
    settings: Settings
    http: httpx.AsyncClient
    docs: DocsIndex
    pool: asyncpg.Pool | None = None

    @classmethod
    def create(cls, settings: Settings, root: Path, pool=None) -> "Tools":
        files = [f.strip() for f in settings.agent_docs.split(",") if f.strip()]
        return cls(
            settings=settings,
            http=httpx.AsyncClient(timeout=10.0),
            docs=DocsIndex.from_files(root, files),
            pool=pool,
        )

    async def call(self, name: str, arguments: dict) -> str:
        handler = getattr(self, f"_{name}", None)
        schema = next((s for s in SCHEMAS if s["function"]["name"] == name), None)
        if schema is None or handler is None:
            return _short({"error": f"нет инструмента {name}"})
        # Маленькие модели добавляют аргументы не из схемы, например count к purge_dlq
        known = schema["function"]["parameters"]["properties"]
        arguments = {k: v for k, v in arguments.items() if k in known}
        try:
            return _short(await handler(**arguments))
        except TypeError as e:
            return _short({"error": f"неверные аргументы: {e}"})
        except (httpx.HTTPError, asyncpg.PostgresError, OSError) as e:
            # Модель видит ошибку и может сказать о ней, а не придумывать данные
            logger.warning("agent tool failed", extra={"tool": name, "error": str(e)})
            return _short({"error": f"{type(e).__name__}: {e}"})

    async def _search_docs(self, query: str) -> list[dict]:
        return [
            {
                "source": c.source,
                "section": c.heading,
                "score": round(s, 2),
                "text": c.text,
            }
            for s, c in self.docs.search(query, k=3)
        ]

    async def _query_logs(self, query: str, minutes: int = 15, limit: int = 20) -> dict:
        limit = max(1, min(limit, 50))
        r = await self.http.post(
            f"{self.settings.victorialogs_url}/select/logsql/query",
            data={
                "query": f"_time:{minutes}m {query} | sort by (_time desc)",
                "limit": limit,
            },
        )
        r.raise_for_status()
        rows = [json.loads(line) for line in r.text.splitlines() if line.strip()]
        records = [{k: row[k] for k in LOG_FIELDS if row.get(k)} for row in rows]
        for record in records:
            if "exception" in record:
                # Хвост стектрейса - сама ошибка, начало - кадры фреймворка
                record["exception"] = record["exception"][-400:]
        return {"count": len(records), "records": records}

    async def _query_metrics(self, promql: str) -> dict:
        r = await self.http.get(
            f"{self.settings.prometheus_url}/api/v1/query", params={"query": promql}
        )
        r.raise_for_status()
        result = r.json()["data"]["result"][:20]
        return {
            "series": [
                {"labels": s["metric"], "value": s.get("value", [None, None])[1]}
                for s in result
            ]
        }

    async def _rabbit(self, method: str, path: str, **kwargs) -> httpx.Response:
        s = self.settings
        r = await self.http.request(
            method,
            f"{s.rabbit_mgmt_url}/api{path}",
            auth=(s.rabbit_mgmt_user, s.rabbit_mgmt_password),
            **kwargs,
        )
        r.raise_for_status()
        return r

    async def _queue(self, name: str) -> dict:
        q = (
            await self._rabbit("GET", f"/queues/{VHOST}/{quote(name, safe='')}")
        ).json()
        return {
            "name": q["name"],
            "messages": q.get("messages", 0),
            "ready": q.get("messages_ready", 0),
            "unacked": q.get("messages_unacknowledged", 0),
            "consumers": q.get("consumers", 0),
            "max_length": q.get("arguments", {}).get("x-max-length"),
        }

    async def _queue_status(self) -> list[dict]:
        return [
            await self._queue(self.settings.queue_name),
            await self._queue(dlq(self.settings).name),
        ]

    async def _get_task(self, task_id: str) -> dict:
        if self.pool is None:
            return {"error": "БД недоступна"}
        try:
            uid = UUID(task_id)
        except ValueError:
            return {"error": "task_id не UUID"}
        return await get_task(self.pool, uid) or {"error": "задачи нет"}

    async def _requeue_dlq(self, count: int, confirm: bool = False) -> dict:
        work, dead = await self._queue_status()
        free = (work["max_length"] or 10**9) - work["messages"]
        count = max(0, min(count, dead["messages"], free))
        if not confirm:
            return {
                "needs_confirmation": True,
                "plan": f"переложить из DLQ в {work['name']} сообщений: {count}, "
                f"всего в DLQ {dead['messages']}, свободно мест {free}",
            }
        moved, returned = 0, 0
        for _ in range(count):
            got = await self._rabbit(
                "POST",
                f"/queues/{VHOST}/{quote(dead['name'], safe='')}/get",
                json={"count": 1, "ackmode": "ack_requeue_false", "encoding": "auto"},
            )
            if not got.json():
                break
            message = got.json()[0]
            properties = message["properties"]
            # Счётчики прошлых попыток остаются в DLQ, в рабочей очереди задача
            # получает x-delivery-limit заново
            properties.get("headers", {}).pop("x-death", None)
            routed = await self._publish(self.settings.queue_name, message, properties)
            if routed:
                moved += 1
            else:
                # Очередь успела заполниться: сообщение уже снято с DLQ, кладём обратно
                await self._publish(dead["name"], message, properties)
                returned += 1
                break
        logger.warning(
            "agent requeued dlq", extra={"moved": moved, "returned": returned}
        )
        return {"moved": moved, "returned_to_dlq": returned}

    async def _publish(self, queue: str, message: dict, properties: dict) -> bool:
        r = await self._rabbit(
            "POST",
            f"/exchanges/{VHOST}/amq.default/publish",
            json={
                "properties": properties,
                "routing_key": queue,
                "payload": message["payload"],
                "payload_encoding": message["payload_encoding"],
            },
        )
        return bool(r.json().get("routed"))

    async def _purge_dlq(self, confirm: bool = False) -> dict:
        dead = await self._queue(dlq(self.settings).name)
        if not confirm:
            return {
                "needs_confirmation": True,
                "plan": f"удалить все сообщения DLQ, сейчас их {dead['messages']}",
            }
        await self._rabbit(
            "DELETE", f"/queues/{VHOST}/{quote(dead['name'], safe='')}/contents"
        )
        logger.warning("agent purged dlq", extra={"messages": dead["messages"]})
        return {"purged": dead["messages"]}
