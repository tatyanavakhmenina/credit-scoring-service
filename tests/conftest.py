from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from credit_scoring.config import settings
from credit_scoring.logging_config import ContextFilter, log_context
from credit_scoring.main import app
from credit_scoring.ml.model import ModelInfo
from credit_scoring.telemetry import metric_views

# Глобальный провайдер ставится один раз за процесс, поэтому здесь, а не в фикстуре
SPANS = InMemorySpanExporter()
METRICS = InMemoryMetricReader()
_tracer_provider = TracerProvider()
_tracer_provider.add_span_processor(SimpleSpanProcessor(SPANS))
trace.set_tracer_provider(_tracer_provider)
metrics.set_meter_provider(
    MeterProvider(metric_readers=[METRICS], views=metric_views(settings))
)

FEATURES = {
    "limit_bal": 200000,
    "education": 2,
    "marriage": 1,
    "age": 35,
    "pay_0": 2,
    "pay_2": 2,
    "pay_3": 0,
    "pay_4": 0,
    "pay_5": 0,
    "pay_6": 0,
    "bill_amt1": 50000,
    "bill_amt2": 48000,
    "bill_amt3": 46000,
    "bill_amt4": 42000,
    "bill_amt5": 40000,
    "bill_amt6": 38000,
    "pay_amt1": 0,
    "pay_amt2": 2000,
    "pay_amt3": 1500,
    "pay_amt4": 1500,
    "pay_amt5": 1500,
    "pay_amt6": 1500,
}


class FakeModel:
    info = ModelInfo("credit-default", "champion", "7", "run-1", threshold=0.5)

    def predict_proba(self, features: dict) -> float:
        return 0.9 if features["pay_0"] > 0 else 0.1

    def decide(self, probability: float) -> str:
        return "reject" if probability >= self.info.threshold else "approve"


class FakeConnection:
    def __init__(self, pool: "FakePool") -> None:
        self.pool = pool

    @asynccontextmanager
    async def transaction(self):
        snapshot = list(self.pool.rows)
        try:
            yield
        except Exception:
            self.pool.rows = snapshot
            raise

    async def execute(self, _query: str, *args) -> None:
        self.pool.rows.append(args)


class FakePool:
    def __init__(self) -> None:
        self.rows: list[tuple] = []

    def acquire(self, timeout: float | None = None):
        @asynccontextmanager
        async def _acquire():
            yield FakeConnection(self)

        return _acquire()


@pytest.fixture
def features() -> dict:
    return dict(FEATURES)


@pytest.fixture
def state():
    app.state.pool = FakePool()
    app.state.broker = SimpleNamespace()
    app.state.model = FakeModel()
    yield app.state
    app.state.pool = app.state.broker = app.state.model = None


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


def metric_points(name: str) -> list:
    for resource in METRICS.get_metrics_data().resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                if metric.name == name:
                    return list(metric.data.data_points)
    return []


def counter_value(name: str, **attributes) -> float:
    return sum(p.value for p in metric_points(name) if dict(p.attributes) == attributes)


@pytest.fixture
def spans():
    SPANS.clear()
    return SPANS


@pytest.fixture
def records(caplog):
    """Записи с полями контекста, как их видит обработчик stdout."""
    caplog.handler.addFilter(ContextFilter())
    token = log_context.set({})
    yield caplog
    log_context.reset(token)
