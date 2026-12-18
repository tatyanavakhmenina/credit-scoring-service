"""Ядовитое сообщение для защиты: один трейс со всеми попытками и переводом в DLQ

Нужен запущенный стенд с профилем traces или observability:

    OTEL_SDK_DISABLED=false OTEL_SERVICE_NAME=poison \
    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 \
    uv run python -m experiments.send_poison

task_id и trace_id будут в строке лога, по ним искать в VictoriaLogs и Jaeger
"""

import asyncio
import logging
from uuid import uuid4

from faststream.rabbit import RabbitBroker
from faststream.rabbit.opentelemetry import RabbitTelemetryMiddleware
from opentelemetry import trace

from credit_scoring.config import settings
from credit_scoring.logging_config import bind_log_context, configure_logging
from credit_scoring.telemetry import setup_telemetry, shutdown_telemetry

logger = logging.getLogger("experiments.poison")
tracer = trace.get_tracer(__name__)


async def send_poison(broker: RabbitBroker, queue: str) -> str:
    """Публикует тело без полей задачи внутри спана, traceparent уходит в заголовок"""
    task_id = f"poison-{uuid4().hex[:8]}"
    bind_log_context(task_id=task_id)
    attributes = {"task.id": task_id}
    with tracer.start_as_current_span("poison message", attributes=attributes):
        await broker.publish(
            {"bad": 1},
            queue=queue,
            message_id=task_id,
            correlation_id=task_id,
            persist=True,
        )
        logger.info("poison message published", extra={"queue": queue})
    return task_id


async def main() -> None:
    broker = RabbitBroker(
        settings.rabbit_url, logger=logger, middlewares=(RabbitTelemetryMiddleware(),)
    )
    await broker.start()
    try:
        await send_poison(broker, settings.queue_name)
    finally:
        await broker.stop()


if __name__ == "__main__":
    configure_logging(settings.log_level)
    setup_telemetry(settings)
    try:
        asyncio.run(main())
    finally:
        shutdown_telemetry()
