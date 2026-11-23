import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, status
from fastapi.concurrency import run_in_threadpool
from faststream.rabbit import RabbitBroker
from faststream.rabbit.opentelemetry import RabbitTelemetryMiddleware
from opentelemetry import metrics
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from credit_scoring import __version__
from credit_scoring.api.process import router as process_router
from credit_scoring.api.v1.endpoints import router as api_v1_router
from credit_scoring.api.v1.tasks import router as tasks_router
from credit_scoring.api.v1.tasks import tasks_total
from credit_scoring.broker import declare_topology
from credit_scoring.config import settings
from credit_scoring.database import create_pool
from credit_scoring.logging_config import configure_logging
from credit_scoring.ml.model import load_model
from credit_scoring.telemetry import (
    export_zeros,
    setup_telemetry,
    shutdown_telemetry,
)

# До создания приложения, чтобы и строки старта uvicorn были в JSON
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)
meter = metrics.get_meter(__name__)
request_duration = meter.create_histogram(
    "api.request.duration", unit="s", description="Длительность ответа по маршруту"
)
# Пробы Docker и end-to-end health приходят каждые 10 с и не нужны на INFO
HEALTH_PATHS = {"/healthz", "/api/v1/health"}


async def _optional(name: str, factory):
    """Сервис поднимается и без зависимости: это видно в /api/v1/health и по 503."""
    try:
        return await factory()
    except Exception:  # noqa: BLE001 - зависимость может упасть с любой ошибкой
        logger.exception("dependency unavailable on startup", extra={"name": name})
        return None


async def _start_broker() -> RabbitBroker:
    broker = RabbitBroker(
        settings.rabbit_url, logger=logger, middlewares=(RabbitTelemetryMiddleware(),)
    )
    await broker.start()
    await declare_topology(broker, settings)
    return broker


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setup_telemetry(settings)
    export_zeros(*((tasks_total, {"result": r}) for r in ("accepted", "rejected")))
    app.state.pool = await _optional(
        "postgres", lambda: create_pool(settings.database_url)
    )
    app.state.broker = await _optional("rabbitmq", _start_broker)
    app.state.model = await _optional(
        "model", lambda: run_in_threadpool(load_model, settings)
    )
    logger.info("app started", extra={"version": __version__})
    yield
    logger.info("graceful shutdown started")
    if app.state.broker:
        await app.state.broker.stop()
    if app.state.pool:
        await app.state.pool.close()
    logger.info("graceful shutdown finished")
    shutdown_telemetry()


app = FastAPI(
    title="Credit Scoring MLOps Service",
    description="Asynchronous microservice for credit scoring model inference",
    version=__version__,
    lifespan=lifespan,
)


def _route_template(request: Request) -> str:
    """Путь с параметрами вместо значений: task_id в лейбле дал бы ряд на задачу"""
    # scope["route"].path здесь без префикса роутера: /tasks/{task_id} вместо
    # /api/v1/tasks/{task_id}, поэтому шаблон собирается из полного пути
    if "route" not in request.scope:
        return "unmatched"
    path = request.url.path
    for name, value in request.path_params.items():
        path = path.replace(str(value), f"{{{name}}}")
    return path


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", uuid4().hex)
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    response.headers["X-Request-ID"] = request_id
    request_duration.record(
        duration,
        {
            "route": _route_template(request),
            "method": request.method,
            "status_code": response.status_code,
        },
    )
    level = logging.DEBUG if request.url.path in HEALTH_PATHS else logging.INFO
    logger.log(
        level,
        "request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": round(duration * 1000, 2),
        },
    )
    return response


@app.get("/healthz", status_code=status.HTTP_200_OK)
async def healthz():
    """Инфраструктурная liveness-проба."""
    return {"status": "ok"}


app.include_router(process_router)
app.include_router(api_v1_router, prefix="/api/v1")
app.include_router(tasks_router, prefix="/api/v1")
# Пробы приходят каждые 10 с, трейс на каждую только засоряет Jaeger
FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,api/v1/health")
