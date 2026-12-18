import asyncio
import contextvars
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime

from faststream import AckPolicy, BaseMiddleware
from faststream.asgi import AsgiFastStream, make_ping_asgi
from faststream.rabbit import Channel, RabbitBroker
from faststream.rabbit.annotations import RabbitMessage
from faststream.rabbit.opentelemetry import RabbitTelemetryMiddleware
from opentelemetry import metrics, trace
from opentelemetry.metrics import CallbackOptions, Observation
from pydantic import ValidationError

from credit_scoring.broker import declare_topology, tasks_queue
from credit_scoring.config import settings
from credit_scoring.database import create_pool, mark_failed, save_result
from credit_scoring.logging_config import bind_log_context, configure_logging
from credit_scoring.ml.model import ScoringModel, load_model
from credit_scoring.schemas import TaskMessage
from credit_scoring.telemetry import (
    export_zeros,
    setup_telemetry,
    shutdown_telemetry,
)

# До создания брокера, чтобы и строки старта uvicorn и FastStream были в JSON
configure_logging(settings.log_level)
logger = logging.getLogger("credit_scoring.worker")
# Ошибку с номером попытки пишет TaskMiddleware внутри спана process, FastStream
# пишет её ещё раз уже вне спана. Свою копию он кладёт в отдельный логгер
handled_error: ContextVar[BaseException | None] = ContextVar(
    "handled_error", default=None
)


class SkipHandledError(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.exc_info is None or record.exc_info[1] is not handled_error.get()


faststream_logger = logging.getLogger("credit_scoring.worker.faststream")
faststream_logger.addFilter(SkipHandledError())
tracer = trace.get_tracer(__name__)
meter = metrics.get_meter(__name__)

tasks_total = meter.create_counter(
    "worker.tasks", unit="{task}", description="Обработанные доставки по результату"
)
inference_duration = meter.create_histogram("worker.inference.duration", unit="s")
task_latency = meter.create_histogram(
    "worker.task.latency", unit="s", description="От created_at до записи результата"
)
in_progress = meter.create_up_down_counter("worker.tasks.in_progress", unit="{task}")
redeliveries_total = meter.create_counter("worker.redeliveries", unit="{delivery}")


def _queue_limit(_options: CallbackOptions) -> list[Observation]:
    # Глубину считает RabbitMQ, лимит x-max-length в его метриках не виден
    # Нужен для линии лимита на дашборде и для алерта на заполнение
    return [Observation(settings.queue_max_length, {"queue": settings.queue_name})]


meter.create_observable_gauge(
    "worker.queue.max_length", callbacks=[_queue_limit], unit="{message}"
)


class InvalidTaskError(Exception):
    """Тело не прошло валидацию: в тексте только поля и типы ошибок"""


@dataclass
class WorkerState:
    model: ScoringModel | None = None
    pool: object | None = None


def redeliveries(headers: dict) -> int:
    return int(headers.get("x-delivery-count", 0))


class TaskMiddleware(BaseMiddleware):
    """task_id и номер попытки для всех записей и спана, учёт исходов и DLQ"""

    async def on_receive(self) -> None:
        # Без сброса: aiormq обрабатывает каждое сообщение в своей asyncio-задаче,
        # а записи Received и Processed FastStream делает вокруг middleware
        bind_log_context(
            task_id=self.msg.correlation_id,
            attempt=redeliveries(self.msg.headers or {}) + 1,
        )

    async def consume_scope(self, call_next, msg):
        delivered_before = redeliveries(msg.headers)
        span = trace.get_current_span()
        span_context = span.get_span_context()
        if span_context.is_valid:
            # Processed FastStream пишет уже вне спана, а по trace_id из записи
            # в VictoriaLogs открывается трейс задачи
            bind_log_context(trace_id=trace.format_trace_id(span_context.trace_id))
        span.set_attribute("task.id", msg.correlation_id or "")
        span.set_attribute("messaging.delivery.attempt", delivered_before + 1)
        if delivered_before:
            redeliveries_total.add(1)
        in_progress.add(1)
        try:
            result = await call_next(msg)
        except ValidationError as e:
            # Текст ValidationError содержит входные данные, то есть запись из файла
            fields = "; ".join(
                f"{'.'.join(map(str, err['loc']))}: {err['type']}"
                for err in e.errors(include_input=False, include_url=False)
            )
            error = InvalidTaskError(fields)
            self._failed(delivered_before, span, error)
            raise error from None
        except Exception as e:
            self._failed(delivered_before, span, e)
            raise
        else:
            tasks_total.add(1, {"result": "ok"})
            return result
        finally:
            in_progress.add(-1)

    @staticmethod
    def _failed(delivered_before: int, span: trace.Span, error: Exception) -> None:
        handled_error.set(error)
        logger.error("task processing failed", exc_info=error)
        if delivered_before < settings.delivery_limit:
            tasks_total.add(1, {"result": "error"})
            return
        tasks_total.add(1, {"result": "dlq"})
        span.add_event("dead-lettered", {"queue": f"{settings.queue_name}.dlq"})
        logger.error("task moved to DLQ", extra={"redeliveries": delivered_before})


state = WorkerState()
executor = ThreadPoolExecutor(
    max_workers=settings.worker_concurrency, thread_name_prefix="inference"
)
broker = RabbitBroker(
    settings.rabbit_url,
    graceful_timeout=settings.graceful_timeout_seconds,
    logger=faststream_logger,
    # Первый внешний: спан process уже открыт, когда TaskMiddleware пишет атрибуты
    middlewares=(RabbitTelemetryMiddleware(), TaskMiddleware),
)


def score(features: dict) -> float:
    """Выполняется в пуле потоков, поэтому не блокирует event loop."""
    info = state.model.info
    attributes = {"model.alias": info.alias, "model.version": info.version}
    with tracer.start_as_current_span("inference", attributes=attributes):
        start = time.perf_counter()
        time.sleep(settings.inference_delay_seconds)
        probability = state.model.predict_proba(features)
        inference_duration.record(time.perf_counter() - start)
        return probability


@broker.subscriber(
    tasks_queue(settings),
    channel=Channel(prefetch_count=settings.effective_prefetch or None),
    # ack только после записи результата, при ошибке — requeue до x-delivery-limit.
    ack_policy=AckPolicy.NACK_ON_ERROR,
)
async def handle_task(task: TaskMessage, message: RabbitMessage) -> None:
    loop = asyncio.get_running_loop()
    # run_in_executor не копирует contextvars: без этого спан inference стал бы
    # корневым, а записи из потока потеряли бы task_id и trace_id
    ctx = contextvars.copy_context()
    try:
        probability = await loop.run_in_executor(
            executor, ctx.run, score, task.features.model_dump()
        )
        with tracer.start_as_current_span("db.save_result"):
            await save_result(
                state.pool,
                task.task_id,
                probability,
                state.model.info.version,
                task.created_at,
            )
        task_latency.record((datetime.now(UTC) - task.created_at).total_seconds())
    except Exception as e:
        if redeliveries(message.headers) >= settings.delivery_limit:
            # Последняя попытка: сообщение уйдёт в DLQ, в БД не должно остаться PENDING.
            await mark_failed(state.pool, task.task_id, str(e), task.created_at)
        raise


async def startup() -> None:
    setup_telemetry(settings)
    export_zeros(
        *((tasks_total, {"result": r}) for r in ("ok", "error", "dlq")),
        (redeliveries_total, {}),
    )
    state.pool = await create_pool(
        settings.database_url, max_size=settings.worker_concurrency
    )
    state.model = await asyncio.to_thread(load_model, settings)


async def declare() -> None:
    await declare_topology(broker, settings)


async def begin_shutdown() -> None:
    logger.info("graceful shutdown started")


async def shutdown() -> None:
    executor.shutdown(wait=True)
    if state.pool:
        await state.pool.close()
    logger.info("graceful shutdown finished")
    shutdown_telemetry()


app = AsgiFastStream(
    broker,
    asgi_routes=[("/healthz", make_ping_asgi(broker, timeout=1.0))],
    on_startup=[startup],
    after_startup=[declare],
    on_shutdown=[begin_shutdown],
    after_shutdown=[shutdown],
)
