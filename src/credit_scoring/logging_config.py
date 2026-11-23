import json
import logging
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from types import MappingProxyType

from opentelemetry import trace

_RESERVED = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}
# Пароль из DSN (amqp://user:pass@, postgresql://user:pass@) может прийти в тексте
# исключения библиотеки, поэтому маскируется уже готовая строка.
_URL_PASSWORD = re.compile(r"(://[^:/@\s\"]+:)[^@\s\"]+@")

log_context: ContextVar[Mapping[str, object]] = ContextVar(
    "log_context", default=MappingProxyType({})
)


def bind_log_context(**fields: object) -> None:
    """Поля попадают во все записи текущей asyncio-задачи и её потомков."""
    log_context.set(log_context.get() | fields)


@contextmanager
def bound_log_context(**fields: object) -> Iterator[None]:
    token = log_context.set(log_context.get() | fields)
    try:
        yield
    finally:
        log_context.reset(token)


class ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        for key, value in log_context.get().items():
            setattr(record, key, value)
        span = trace.get_current_span().get_span_context()
        if span.is_valid:
            record.trace_id = trace.format_trace_id(span.trace_id)
            record.span_id = trace.format_span_id(span.span_id)
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload |= {k: v for k, v in record.__dict__.items() if k not in _RESERVED}
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        line = json.dumps(payload, ensure_ascii=False, default=str)
        return _URL_PASSWORD.sub(r"\1***@", line)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(ContextFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    # uvicorn и mlflow ставят свои текстовые обработчики, переводим их на общий формат
    for name in ("uvicorn", "uvicorn.error", "mlflow"):
        library = logging.getLogger(name)
        library.handlers.clear()
        library.propagate = True
    logging.getLogger("uvicorn.access").disabled = True
