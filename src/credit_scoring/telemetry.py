from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.asyncpg import AsyncPGInstrumentor
from opentelemetry.instrumentation.system_metrics import SystemMetricsInstrumentor
from opentelemetry.metrics import Counter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import (
    DropAggregation,
    ExplicitBucketHistogramAggregation,
    View,
)
from opentelemetry.sdk.resources import SERVICE_VERSION, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from credit_scoring import __version__
from credit_scoring.config import Settings

# Ответ API: INSERT и publisher confirm за миллисекунды, сверху таймаут публикации 1 с
API_BUCKETS = [0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5]
# От создания задачи до записи: под противодавлением это секунды ожидания в очереди
TASK_BUCKETS = [0.25, 0.5, 1.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 60.0]
SHUTDOWN_TIMEOUT_MS = 3000
# inference не бывает быстрее INFERENCE_DELAY_SECONDS, поэтому сетка гуще прямо над ним
INFERENCE_MULTIPLIERS = [0.5, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0]


def inference_buckets(delay_seconds: float) -> list[float]:
    # Без округления 0.2 * 1.5 = 0.30000000000000004 и такой же le в Prometheus
    return [round(delay_seconds * m, 6) for m in INFERENCE_MULTIPLIERS]


def metric_views(settings: Settings) -> list[View]:
    return [
        View(
            instrument_name="worker.inference.duration",
            aggregation=ExplicitBucketHistogramAggregation(
                inference_buckets(settings.inference_delay_seconds)
            ),
        ),
        View(
            instrument_name="worker.task.latency",
            aggregation=ExplicitBucketHistogramAggregation(TASK_BUCKETS),
        ),
        View(
            instrument_name="api.request.duration",
            aggregation=ExplicitBucketHistogramAggregation(API_BUCKETS),
        ),
        # Дубли api.request.duration и worker.*, к тому же с бакетами по умолчанию
        View(instrument_name="http.server.*", aggregation=DropAggregation()),
        View(instrument_name="messaging.*", aggregation=DropAggregation()),
    ]


def build_resource() -> Resource:
    # service.instance.id SDK генерирует сам (UUID на процесс): у реплик после
    # --scale одинаковое окружение, задать его через env по-разному нельзя
    # Версия по умолчанию из пакета, OTEL_RESOURCE_ATTRIBUTES её перекрывает
    return Resource({SERVICE_VERSION: __version__}).merge(Resource.create())


def setup_telemetry(settings: Settings) -> None:
    """Экспорт по OTLP, адрес, семплер и имя сервиса берутся из OTEL_*"""
    resource = build_resource()
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(tracer_provider)

    reader = PeriodicExportingMetricReader(OTLPMetricExporter())
    metrics.set_meter_provider(
        MeterProvider(
            resource=resource, metric_readers=[reader], views=metric_views(settings)
        )
    )
    SystemMetricsInstrumentor(config={"process.memory.usage": None}).instrument()
    AsyncPGInstrumentor().instrument()


def export_zeros(*series: tuple[Counter, dict]) -> None:
    """Нулевая точка до первого события

    increase() и rate() теряют всё, что ряд накопил до первой точки в Prometheus,
    а без нуля панели отказов, ошибок и DLQ пустые до первого случая
    """
    for counter, attributes in series:
        counter.add(0, attributes)
    metrics.get_meter_provider().force_flush(timeout_millis=SHUTDOWN_TIMEOUT_MS)


def shutdown_telemetry() -> None:
    """Отправляет накопленное: без этого источник теряет метрики последних секунд"""
    # Каждая отправка ограничена OTEL_EXPORTER_OTLP_TIMEOUT, без Collector выход
    # задерживается на секунды
    trace.get_tracer_provider().shutdown()
    metrics.get_meter_provider().shutdown(timeout_millis=SHUTDOWN_TIMEOUT_MS)
