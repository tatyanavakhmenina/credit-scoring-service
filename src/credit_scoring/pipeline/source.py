import asyncio
import csv
import logging
import random
import signal
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid5

from faststream.rabbit import RabbitBroker
from faststream.rabbit.opentelemetry import RabbitTelemetryMiddleware
from opentelemetry import metrics, trace

from credit_scoring.broker import QueueOverloadedError, declare_topology, publish_task
from credit_scoring.config import Settings, settings
from credit_scoring.logging_config import (
    bind_log_context,
    configure_logging,
    log_context,
)
from credit_scoring.schemas import FEATURE_COLUMNS, CreditFeatures, TaskMessage
from credit_scoring.telemetry import (
    export_zeros,
    setup_telemetry,
    shutdown_telemetry,
)

logger = logging.getLogger("credit_scoring.source")
tracer = trace.get_tracer(__name__)
meter = metrics.get_meter(__name__)

published_total = meter.create_counter("source.published", unit="{task}")
rejections_total = meter.create_counter("source.broker.rejections", unit="{nack}")
wait_seconds_total = meter.create_counter(
    "source.wait.duration", unit="s", description="Суммарные паузы перед повтором"
)


def read_tasks(path: str, batch_id: str, limit: int) -> Iterator[TaskMessage]:
    """Читает файл лениво: в памяти источника всегда не больше одной задачи."""
    produced = 0
    while produced < limit:
        with open(path, newline="") as file:
            for row in csv.DictReader(file):
                if produced >= limit:
                    return
                yield TaskMessage(
                    task_id=uuid5(NAMESPACE_URL, f"{batch_id}:{produced}"),
                    features=CreditFeatures(**{k: row[k] for k in FEATURE_COLUMNS}),
                    created_at=datetime.now(UTC),
                )
                produced += 1


@dataclass
class Backpressure:
    """Ожидание по всему источнику: в лог только вход в ожидание и выход из него"""

    waiting_since: float | None = None
    rejections: int = 0

    def rejected(self) -> None:
        self.rejections += 1
        if self.waiting_since is None:
            self.waiting_since = time.monotonic()
            logger.warning("queue full, source waits")

    def accepted(self) -> None:
        if self.waiting_since is None:
            return
        logger.info(
            "queue accepts again, source resumes",
            extra={
                "rejections": self.rejections,
                "waited_s": round(time.monotonic() - self.waiting_since, 3),
            },
        )
        self.waiting_since = None
        self.rejections = 0


async def publish_with_backoff(
    publish: Callable[[], Awaitable[None]],
    initial_delay: float,
    max_delay: float,
    backpressure: Backpressure,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> int:
    """Повторяет публикацию с экспоненциальной задержкой, пока брокер не примет"""
    rejections = 0
    delay = initial_delay
    while True:
        try:
            await publish()
        except QueueOverloadedError:
            rejections += 1
            pause = delay * random.uniform(0.5, 1.0)
            rejections_total.add(1)
            wait_seconds_total.add(pause)
            backpressure.rejected()
            with tracer.start_as_current_span(
                "source backoff",
                attributes={"source.attempt": rejections, "source.backoff_s": pause},
            ):
                await sleep(pause)
            delay = min(delay * 2, max_delay)
        else:
            backpressure.accepted()
            return rejections


async def run_source(cfg: Settings) -> None:
    broker = RabbitBroker(
        cfg.rabbit_url, logger=logger, middlewares=(RabbitTelemetryMiddleware(),)
    )
    await broker.start()
    await declare_topology(broker, cfg)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    published = rejected = 0
    backpressure = Backpressure()
    export_zeros(
        (published_total, {}), (rejections_total, {}), (wait_seconds_total, {})
    )
    report_at = time.monotonic() + 5
    window_published = 0
    for task in read_tasks(cfg.source_file, cfg.source_batch_id, cfg.source_max_tasks):
        if stop.is_set():
            logger.info("source stopping on signal", extra={"published": published})
            break
        # Свой корневой трейс на задачу: пакет в одном трейсе дал бы тысячи спанов
        token = bind_log_context(task_id=str(task.task_id))
        try:
            with tracer.start_as_current_span(
                "source task",
                attributes={
                    "task.id": str(task.task_id),
                    "source.batch_id": cfg.source_batch_id,
                },
            ):
                rejected += await publish_with_backoff(
                    lambda t=task: publish_task(broker, t, cfg),
                    cfg.source_backoff_initial_seconds,
                    cfg.source_backoff_max_seconds,
                    backpressure,
                )
        finally:
            # Записи о ходе и окончании прогона уже не про конкретную задачу
            log_context.reset(token)
        published_total.add(1)
        published += 1
        window_published += 1
        if time.monotonic() >= report_at:
            logger.info(
                "source progress",
                extra={
                    "published": published,
                    "rejected": rejected,
                    "rate_per_s": window_published / 5,
                },
            )
            window_published = 0
            report_at = time.monotonic() + 5
    logger.info("source finished", extra={"published": published, "rejected": rejected})
    await broker.stop()


if __name__ == "__main__":
    configure_logging(settings.log_level)
    setup_telemetry(settings)
    try:
        asyncio.run(run_source(settings))
    finally:
        shutdown_telemetry()
