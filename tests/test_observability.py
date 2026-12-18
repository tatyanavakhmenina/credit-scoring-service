import json
import logging
from uuid import uuid4

import pytest
from faststream.rabbit import TestRabbitBroker
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from credit_scoring.api.v1 import tasks
from credit_scoring.broker import QueueOverloadedError
from credit_scoring.config import Settings, settings
from credit_scoring.logging_config import (
    ContextFilter,
    JsonFormatter,
    bind_log_context,
    configure_logging,
    log_context,
)
from credit_scoring.pipeline import worker
from credit_scoring.pipeline.source import Backpressure, publish_with_backoff
from credit_scoring.telemetry import (
    API_BUCKETS,
    TASK_BUCKETS,
    inference_buckets,
)
from experiments.send_poison import send_poison
from tests.conftest import FakeModel, counter_value, metric_points

tracer = trace.get_tracer(__name__)


def _format(record: logging.LogRecord) -> dict:
    ContextFilter().filter(record)
    return json.loads(JsonFormatter().format(record))


def test_log_line_has_task_and_trace_ids():
    record = logging.makeLogRecord({"msg": "x", "levelname": "INFO"})
    token = bind_log_context(task_id="t-1")
    with tracer.start_as_current_span("s") as span:
        line = _format(record)
    log_context.reset(token)

    assert line["task_id"] == "t-1"
    assert line["trace_id"] == trace.format_trace_id(span.get_span_context().trace_id)
    assert line["span_id"] == trace.format_span_id(span.get_span_context().span_id)


def test_log_context_is_not_left_after_reset():
    log_context.reset(bind_log_context(task_id="t-1"))
    line = _format(logging.makeLogRecord({"msg": "x"}))

    assert "task_id" not in line
    assert "trace_id" not in line


def test_dsn_password_is_masked():
    record = logging.makeLogRecord(
        {"msg": "connect to amqp://guest:s3cret@rabbitmq:5672/ failed"}
    )
    line = JsonFormatter().format(record)

    assert "s3cret" not in line
    assert "amqp://guest:***@rabbitmq" in line


def test_inference_buckets_follow_configured_delay():
    buckets = inference_buckets(0.2)

    assert buckets == sorted(buckets)
    assert buckets[0] < 0.2 < buckets[-1]
    # Реальное время 0.2 с + predict должно различаться по соседним бакетам
    assert sum(0.2 <= b <= 0.3 for b in buckets) >= 4


def _message(features: dict) -> dict:
    return {
        "task_id": str(uuid4()),
        "features": features,
        "created_at": "2026-11-06T10:00:00+00:00",
    }


@pytest.fixture
def stored(monkeypatch):
    async def save_result(*_args):
        pass

    async def mark_failed(*_args):
        pass

    monkeypatch.setattr(worker, "save_result", save_result)
    monkeypatch.setattr(worker, "mark_failed", mark_failed)
    monkeypatch.setattr(worker.settings, "inference_delay_seconds", 0)
    worker.state.model = FakeModel()
    yield
    worker.state.model = None


async def test_worker_continues_publisher_trace(stored, features, spans):
    message = _message(features)
    async with TestRabbitBroker(worker.broker) as broker:
        with tracer.start_as_current_span("POST /api/v1/tasks") as root:
            await broker.publish(
                message, queue=settings.queue_name, correlation_id=message["task_id"]
            )

    by_name = {s.name: s for s in spans.get_finished_spans()}
    process = next(s for name, s in by_name.items() if name.endswith(" process"))
    inference, db = by_name["inference"], by_name["db.save_result"]
    trace_id = root.get_span_context().trace_id

    assert {process.context.trace_id, inference.context.trace_id} == {trace_id}
    assert inference.parent.span_id == process.context.span_id
    assert db.parent.span_id == process.context.span_id
    assert inference.attributes["model.version"] == "7"
    assert process.attributes["task.id"] == message["task_id"]


async def test_inference_histogram_uses_configured_buckets(stored, features):
    async with TestRabbitBroker(worker.broker) as broker:
        await broker.publish(_message(features), queue=settings.queue_name)

    (point,) = metric_points("worker.inference.duration")
    # stored обнуляет задержку уже после того, как бакеты взяты из конфигурации
    assert list(point.explicit_bounds) == inference_buckets(
        Settings().inference_delay_seconds
    )


async def test_task_latency_counts_from_creation(stored, features):
    async with TestRabbitBroker(worker.broker) as broker:
        await broker.publish(_message(features), queue=settings.queue_name)

    (point,) = metric_points("worker.task.latency")
    assert list(point.explicit_bounds) == TASK_BUCKETS
    # created_at в сообщении из прошлого, всё попадает в последний бакет
    assert point.bucket_counts[-1] == point.count


async def test_last_failure_goes_to_dlq_with_task_id(
    stored, features, records, spans, monkeypatch
):
    monkeypatch.setattr(worker, "score", _raise)
    message = _message(features)
    dlq_before = counter_value("worker.tasks", result="dlq")
    async with TestRabbitBroker(worker.broker) as broker:
        with pytest.raises(RuntimeError):
            await broker.publish(
                message,
                queue=settings.queue_name,
                correlation_id=message["task_id"],
                headers={"x-delivery-count": settings.delivery_limit},
            )

    process = next(s for s in spans.get_finished_spans() if s.name.endswith(" process"))
    by_message = {r.getMessage(): r for r in records.records}
    failed, dlq = by_message["task processing failed"], by_message["task moved to DLQ"]
    for record in (failed, dlq):
        assert record.levelno == logging.ERROR
        assert record.task_id == message["task_id"]
        assert record.attempt == settings.delivery_limit + 1
        # Запись сделана внутри спана process, пока он открыт
        assert record.span_id == trace.format_span_id(process.context.span_id)
    assert failed.exc_info[0] is RuntimeError
    assert process.status.status_code == StatusCode.ERROR
    assert process.attributes["messaging.delivery.attempt"] == 4
    assert {e.name for e in process.events} == {"exception", "dead-lettered"}
    assert counter_value("worker.tasks", result="dlq") == dlq_before + 1


async def test_invalid_body_does_not_leak_into_error(stored):
    poison = {"task_id": str(uuid4()), "features": {"secret": "4111-1111"}}
    async with TestRabbitBroker(worker.broker) as broker:
        with pytest.raises(worker.InvalidTaskError) as error:
            await broker.publish(poison, queue=settings.queue_name)

    assert "4111" not in str(error.value)
    assert "features.limit_bal: missing" in str(error.value)


async def test_503_is_measured_and_traced(client, state, features, spans, monkeypatch):
    async def publish(_broker, _message, _settings):
        raise QueueOverloadedError("nack")

    monkeypatch.setattr(tasks, "publish_task", publish)
    before = sum(
        p.count
        for p in metric_points("api.request.duration")
        if p.attributes["status_code"] == 503
        and p.attributes["route"] == "/api/v1/tasks"
    )

    response = await client.post("/api/v1/tasks", json=features)

    assert response.status_code == 503
    points = [
        p
        for p in metric_points("api.request.duration")
        if p.attributes["status_code"] == 503
        and p.attributes["route"] == "/api/v1/tasks"
    ]
    assert list(points[0].explicit_bounds) == API_BUCKETS
    assert sum(p.count for p in points) == before + 1
    server = next(s for s in spans.get_finished_spans() if "task.id" in s.attributes)
    assert server.status.status_code == StatusCode.ERROR
    assert {"exception", "rejected with 503"} <= {e.name for e in server.events}


async def test_backoff_is_visible_as_child_spans(spans):
    attempts = iter([True, True, False])

    async def publish():
        if next(attempts):
            raise QueueOverloadedError("full")

    async def sleep(_delay):
        pass

    rejected_before = counter_value("source.broker.rejections")
    with tracer.start_as_current_span("source task") as task_span:
        await publish_with_backoff(publish, 0.1, 1.0, Backpressure(), sleep=sleep)

    backoffs = [s for s in spans.get_finished_spans() if s.name == "source backoff"]
    assert [s.attributes["source.attempt"] for s in backoffs] == [1, 2]
    parent_id = task_span.get_span_context().span_id
    assert {s.parent.span_id for s in backoffs} == {parent_id}
    assert counter_value("source.broker.rejections") == rejected_before + 2


async def test_route_label_has_no_task_id(client, state, monkeypatch):
    async def get_task(_pool, _task_id):
        return None

    monkeypatch.setattr(tasks, "get_task", get_task)

    response = await client.get(f"/api/v1/tasks/{uuid4()}")

    assert response.status_code == 404

    routes = {p.attributes["route"] for p in metric_points("api.request.duration")}
    assert "/api/v1/tasks/{task_id}" in routes
    assert not any(len(r) > 40 for r in routes)


def _raise(_features: dict) -> float:
    raise RuntimeError("model failed")


def test_queue_limit_is_exported_for_dashboard_and_alert():
    (point,) = metric_points("worker.queue.max_length")

    assert point.value == settings.queue_max_length
    assert dict(point.attributes) == {"queue": settings.queue_name}


def test_faststream_copy_of_handled_error_is_dropped():
    error = RuntimeError("model failed")
    worker.handled_error.set(error)
    other = RuntimeError("connection lost")
    copy = logging.makeLogRecord({"exc_info": (RuntimeError, error, None)})
    unrelated = logging.makeLogRecord({"exc_info": (RuntimeError, other, None)})

    assert not worker.SkipHandledError().filter(copy)
    assert worker.SkipHandledError().filter(unrelated)
    worker.handled_error.set(None)


async def test_poison_script_keeps_one_trace(stored, spans):
    async with TestRabbitBroker(worker.broker) as broker:
        with pytest.raises(worker.InvalidTaskError):
            await send_poison(broker, settings.queue_name)

    finished = spans.get_finished_spans()
    root = next(s for s in finished if s.name == "poison message")
    process = next(s for s in finished if s.name.endswith(" process"))
    assert process.context.trace_id == root.context.trace_id
    assert process.attributes["task.id"] == root.attributes["task.id"]


def test_library_loggers_use_common_json_format(capsys):
    configure_logging("INFO")
    logging.getLogger("faststream").info("FastStream app starting...")
    logging.getLogger("uvicorn.error").info(
        "Started", extra={"color_message": "[36mStarted[0m"}
    )

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["logger"] for line in lines] == ["faststream", "uvicorn.error"]
    assert "color_message" not in lines[1]
