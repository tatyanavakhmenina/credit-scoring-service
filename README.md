# Credit Scoring MLOps Service

Сервис прогноза дефолта по кредитной карте: FastAPI, модель из MLflow Model Registry и конвейер пакетного скоринга на FastStream и RabbitMQ с противодавлением.

Данные: [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), 30 000 клиентов, 22 признака, доля дефолтов 22%. Пол из признаков исключён.

## Запуск

Нужны Docker и [uv](https://docs.astral.sh/uv/). Настройки по умолчанию работают без `.env`; порты и пароли меняются по образцу `.env.example`.

```bash
uv sync --group train
docker compose up -d --wait mlflow

uv run --group train python -m training.eda
uv run --group train python -m training.train
uv run --group train python -m training.promote

docker compose up -d --build --wait
```

| Что | Адрес |
|---|---|
| API и Swagger | http://localhost:8000/docs |
| MLflow UI | http://localhost:5001 |
| RabbitMQ Management (guest / guest) | http://localhost:15672 |

Тесты и проверки:

```bash
uv run pytest --cov
uv run pytest -m "not integration"
uv run pre-commit install
uv run pre-commit run --all-files
```

Интеграционным тестам нужен Docker. На Docker Desktop, если не стартует Ryuk, задайте `TESTCONTAINERS_RYUK_DISABLED=true`.

На Windows aio-pika рвёт соединение с контейнером по `localhost`, помогает `TESTCONTAINERS_HOST_OVERRIDE=127.0.0.1`

## Эндпоинты

| Метод и путь | Назначение |
|---|---|
| `GET /healthz` | liveness: процесс отвечает. Без версии API, потому что контракт с инфраструктурой не версионируется |
| `GET /api/v1/version` | версия из метаданных пакета (единый источник — `pyproject.toml`) и git SHA сборки |
| `GET /api/v1/health` | end-to-end: версии и время ответа PostgreSQL, RabbitMQ, MLflow; текущая модель. При отказе компонента — 503 |
| `POST /process` | синхронный inference моделью, загруженной при старте; в ответе версия модели |
| `POST /api/v1/tasks` | постановка задачи в очередь: 202 или сразу 503 с `Retry-After` |
| `GET /api/v1/tasks/{id}` | статус и результат задачи |

## Структура

```text
src/credit_scoring/
├── main.py            # приложение, lifespan, логирование запросов
├── config.py          # настройки из окружения
├── database.py        # asyncpg, идемпотентная запись результата
├── broker.py          # топология RabbitMQ, публикация с подтверждением
├── api/               # эндпоинты и проверки компонентов
├── ml/                # загрузка модели по alias, признаки
└── pipeline/          # worker.py и source.py — независимые процессы
training/              # EDA, обучение, назначение alias
experiments/           # нагрузочный эксперимент и проверки надёжности
docker/                # образ MLflow, конфиг RabbitMQ
.github/workflows/     # CI и CD
```

## CI/CD

- **CI** (`ci.yml`) на pull request и push в `main`: `ruff check`, `ruff format --check`, тесты с интеграционными, coverage не ниже 75%. Любая ошибка роняет pipeline.
- **CD** (`cd.yml`) публикует образ в GHCR:
  - push в `main` после успешного CI → `sha-<commit>` и `main`: каждый проверенный коммит можно развернуть и откатить;
  - тег `vX.Y.Z` → `X.Y.Z`, `X.Y`, `latest`: тег обязан совпасть с версией в `pyproject.toml`, поэтому `/api/v1/version` не расходится с образом;
  - pull request образ не публикует: чужой код не должен попадать в реестр.

Образ многоэтапный, запускается не от root; слой зависимостей кэшируется отдельно от кода. Версия читается из метаданных установленного пакета, поэтому пакет ставится в образ, а не только зависимости.

## MLflow

Tracking Server с отдельными хранилищами: Backend Store — PostgreSQL (эксперименты, параметры, метрики, реестр), Artifact Store — S3 на RustFS (файлы и модели). Клиенты работают с артефактами через сервер (`--serve-artifacts`), поэтому ключи S3 им не нужны.

Основная метрика — ROC-AUC: классы несбалансированы, а порог решения зависит от бизнеса. Дополнительные: PR-AUC, F1, precision, recall, Brier. Модель выбирается по валидации, тест нужен для итоговой оценки. Порог подбирается по F1 на валидации и хранится в теге версии модели.

| Версия | Run | val ROC-AUC | test ROC-AUC | test F1 |
|---|---|---|---|---|
| 1 | baseline-logreg | 0.7024 | 0.7242 | 0.5149 |
| 2 | logreg-features-balanced | 0.7425 | 0.7617 | 0.5369 |
| 3 | xgboost-default | 0.7516 | 0.7683 | 0.5260 |
| 4 (`champion`) | xgboost-tuned-features | 0.7772 | 0.7907 | 0.5554 |

Смена версии без правок кода:

```bash
uv run --group train python -m training.promote --version 2
docker compose restart app worker
```

До перезапуска сервис продолжает работать старой версией, потому что модель загружается один раз при старте.

## Конвейер и противодавление

```text
source ──publisher confirms──▶ quorum-очередь (200) ──prefetch=4──▶ worker (4 потока) ──▶ PostgreSQL
POST /api/v1/tasks ──────────▶        │ после 3 повторных доставок
   полна очередь → сразу 503          ▼
                                     DLQ
```

| Решение | Значение | Почему |
|---|---|---|
| Брокер → воркер | `prefetch_count = WORKER_CONCURRENCY = 4` | В воркере не бывает сообщений, которые ждут свободный поток и занимают память. Простой из-за подтверждения мал: задержка сети намного меньше времени inference (0.2 с). При падении повторно доставляются максимум 4 сообщения |
| Без блокировки event loop | `run_in_executor` с пулом на 4 потока | На стенде `/healthz` воркера отвечал за десятки миллисекунд при полной загрузке |
| Воркер → источник | `x-overflow: reject-publish` + publisher confirms | Сигнал приходит от самого брокера на каждое сообщение |
| Реакция источника | экспоненциальная задержка 0.05–2 с с jitter | Нет busy loop. Файл читается лениво, поэтому в памяти одна задача |
| Подтверждение | `AckPolicy.NACK_ON_ERROR` | ack только после записи в БД |
| Повторы | `x-delivery-limit: 3`, затем DLQ | Счётчик ведёт брокер, он сохраняется при падении воркера. Поэтому очередь quorum |
| Идемпотентность | `PRIMARY KEY (task_id)` и `ON CONFLICT` | Гонка невозможна на уровне БД. `task_id` источника детерминирован (`uuid5(batch, номер)`) |

**Отвергнутые варианты.** Опрос глубины через Management API: данные отстают (мы видели задержку больше 3 секунд на новой очереди) и нужен отдельный канал. `drop-head`: теряет старые задачи. Фиксированный лимит частоты: это rate limiting, он не следует за реальной пропускной способностью. Memory alarm брокера: блокирует всех издателей узла, а не одну очередь.

**Отвергнутые ack-политики.** `ACK_FIRST` теряет задачу при падении воркера. `REJECT_ON_ERROR` отправляет в DLQ при первой же временной ошибке. `MANUAL` даёт то же самое ценой лишнего кода.

**Граница системы.** Внешнего клиента нельзя замедлить: можно только быстро отказать, поэтому `POST /api/v1/tasks` — это сброс нагрузки, а не противодавление. `INSERT` и публикация идут в одной транзакции, которая фиксируется только после confirm. При отказе брокера запись откатывается, поэтому `PENDING` не остаётся. Воркер не обгонит вставку: его `INSERT` по тому же ключу ждёт коммита.

`Retry-After` = длина очереди / пропускная способность одного воркера = 200 / (4 / 0.2) = 10 с. Очередь откроется раньше (см. ниже), но большая пауза не даёт всем клиентам вернуться одновременно.

### Особенности quorum-очереди

Обе измерены на стенде:

- **Лимит мягкий.** При `x-max-length=5` брокер принимает 6-е сообщение и отказывает с 7-го. Под нагрузкой пик глубины составил 205 при лимите 200.
- **Гистерезис.** После переполнения приём возобновляется только при падении длины до 80% лимита. При лимите 20 публикация прошла на глубине 16. Поэтому глубина ходит пилой между 160 и лимитом.

## Эксперимент

`uv run --group train python -m experiments.run_load` (нужен запущенный стенд). Условия: inference 0.2 с, 4 потока на воркер, лимит CPU воркера 1 ядро, источник ограничен 30 000 задач, замер каждые 3 с. Средние значения — по установившемуся участку. Сырые данные лежат в `experiments/results/`.

![Сравнение сценариев](experiments/results/comparison.png)

| Сценарий | Источник, задач/с | Воркеры, задач/с | Время задачи, с | Макс. глубина | Память воркеров, МБ | Рост памяти RabbitMQ, МБ |
|---|---|---|---|---|---|---|
| Без ограничений | до ~970, пока не кончились задачи | 18.0 | 54.9 и растёт до 80 | 29 335 | 234 | ~45 |
| Очередь без лимита, prefetch=4 | до ~960 | 17.1 | 55.3 и растёт до 80 | 29 452 | 179 | ~47 |
| Backpressure, 1 воркер | 16.7 | 17.1 | 10.3 | 205 | 180 | не растёт |
| Backpressure, до второго воркера | 17.2 | 17.1 | 10.3 | 201 | 179 | не растёт |
| Backpressure, 2 воркера | 34.4 | 33.9 | 5.1 | 201 | 358 (сумма) | не растёт |

Выводы:

1. Без ограничений источник быстрее воркера в десятки раз, и задачи копятся в брокере. Время задачи растёт линейно и остановилось на 80 с только потому, что у источника кончились задачи.
2. С противодавлением скорость источника сама совпала со скоростью воркера (16.7 и 17.1), хотя лимита частоты нигде нет.
3. Второй воркер удвоил пропускную способность и скорость источника (с 17 до 34 задач/с) и вдвое сократил время задачи, без правок кода. Глубина осталась у лимита: очередь работает как буфер.
4. Без prefetch воркер забирает всю очередь себе в память: 234 МБ против 179 МБ.
5. Память источника одинакова во всех сценариях (42 МБ): задачи не копятся в нём ни при каких условиях.

Ограничения замера: сообщения маленькие, поэтому абсолютный рост памяти скромный; важен характер роста, а не мегабайты. Базовая память брокера менялась от прогона к прогону, поэтому сравнивается рост внутри сценария. Теоретический максимум воркера 20 задач/с, реальный 17 из-за самого inference и записи в БД при лимите в одно ядро.

### Проверки надёжности

`uv run --group train python -m experiments.check_reliability`. Результат сохраняется в `experiments/results/reliability.json`.

| Проверка | Результат |
|---|---|
| SIGTERM воркеру под нагрузкой, 2 воркера, 600 задач | 600 строк DONE, 0 в DLQ, принятые сообщения дообработаны перед выходом |
| SIGKILL воркеру под нагрузкой, 600 задач | 600 строк DONE: задачи доставлены повторно, дублей нет |
| `/healthz` воркера во время inference | максимум 32–71 мс по прогонам, в работе 8 сообщений |
| Некорректное сообщение | попало в DLQ после исчерпания попыток |
| 260 запросов к API без воркеров | 201 принят, 59 получили 503 с `Retry-After: 10` (не дольше 8 мс), в БД 201 строка, в очереди 201 |

## Наблюдаемость

Приложение пишет JSON в stdout, трейсы и метрики отправляет по OTLP в Collector и не знает, куда они уходят дальше

```text
app, worker, source ──stdout──▶ Docker ──▶ Vector ──▶ VictoriaLogs ──┐
        │                                                            │
        └──OTLP──▶ OTel Collector ──▶ Jaeger (трейсы)                ├──▶ Grafana
                          └─────────▶ Prometheus (метрики) ◀─pull── RabbitMQ :15692
```

### Стек

| Что | Выбор | Почему |
|---|---|---|
| Логи в коде | `logging` + свой `JsonFormatter` | без новой зависимости, логи uvicorn, FastStream, aio-pika и mlflow идут через тот же корневой обработчик и выходят в том же JSON |
| Контекст задачи | `contextvars` | aiormq обрабатывает каждое сообщение в своей asyncio-задаче, поля видны во всех записях обработчика, в том числе в записи FastStream об ошибке |
| Агент логов | Vector | один бинарник, `docker_logs` с фильтром по label проекта, разбор JSON на VRL, дисковый буфер на случай недоступного хранилища |
| Хранилище логов | VictoriaLogs | ищет по любому полю без лейблов, поэтому `task_id` и `trace_id` остаются полями<br>Loki индексирует только лейблы и для поиска по `task_id` перебирает весь поток, ELK требует heap и около 3 ГБ |
| Трейсы | OTel SDK → Collector → Jaeger 2.20 | образ на alpine, есть healthcheck через `healthcheckv2`, badger на томе с TTL 48 ч<br>у Tempo образ distroless без shell, healthcheck в compose не написать<br>с 2.21 Jaeger убрал HTTP API поиска, через который работает источник Jaeger в Grafana |
| Метрики приложения | push по OTLP через Collector в Prometheus | источник живёт минуты и завершается, pull мог не застать последние значения, перед выходом источник делает `shutdown()` провайдера и отправляет всё накопленное, приложению нужен один адрес Collector для трейсов и метрик |
| Метрики RabbitMQ | pull, Prometheus опрашивает плагин на 15692 | глубину и неподтверждённые считает сам брокер |
| Хранилище метрик | Prometheus 3 | принимает OTLP сам (`--web.enable-otlp-receiver`) и хранит exemplars, из точки на графике латентности открывается трейс |
| Grafana | только provisioning | источники, дашборд и алерты в `observability/grafana`, после `down -v` поднимаются заново без кликов |

Инструментация: FastAPI и asyncpg - автоинструментация, RabbitMQ - `RabbitTelemetryMiddleware` FastStream, остальное ручные спаны

Память процессов - `process.memory.usage` из `opentelemetry-instrumentation-system-metrics`

### Запуск

Нужен Docker Compose 2.20+ (`include`)

```bash
cp .env.example .env                          # в нём OTEL_SDK_DISABLED=true
docker compose up -d                          # только приложение, логи в stdout
docker compose --profile logs up -d           # + Vector и VictoriaLogs

export OTEL_SDK_DISABLED=false                # PowerShell: $env:OTEL_SDK_DISABLED="false"
docker compose --profile traces up -d         # + Collector и Jaeger
docker compose --profile metrics up -d        # + Collector и Prometheus
docker compose --profile observability up -d  # всё, включая Grafana
docker compose --profile load up -d source    # нагрузка из ДЗ4
```

| Что | Адрес |
|---|---|
| Grafana (admin / `GRAFANA_ADMIN_PASSWORD`) | http://localhost:3000, дашборд «Конвейер» |
| Prometheus | http://localhost:9090 |
| VictoriaLogs UI | http://localhost:9428/select/vmui |
| Jaeger UI | http://localhost:16686 |

Вся телеметрия настраивается окружением: `LOG_LEVEL`, `OTEL_SERVICE_NAME`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_TRACES_SAMPLER`, `OTEL_RESOURCE_ATTRIBUTES`, `OTEL_METRIC_EXPORT_INTERVAL`, `OTEL_EXPORTER_OTLP_TIMEOUT`, `OTEL_SDK_DISABLED`

В коде адресов нет, `depends_on` приложения не ссылается на сервисы наблюдаемости

`OTEL_SDK_DISABLED` по умолчанию `true`: при обычном `up` без Collector SDK каждые 5 с писал бы ERROR о неудачном экспорте

Если Collector пропал при включённом экспорте, SDK пробует отправить пачку в фоновом потоке не дольше `OTEL_EXPORTER_OTLP_TIMEOUT`, пишет ERROR и выбрасывает её, запросы и обработка не ждут

Python SDK читает этот таймаут в секундах, в compose 2 с, по умолчанию было бы 10 с и на столько же задерживалась бы остановка сервиса

`service.version` задаёт `OTEL_RESOURCE_ATTRIBUTES` из `GIT_SHA`, без него берётся версия пакета

### Логи

Поля каждой записи: `ts`, `level`, `logger`, `message`, внутри задачи `task_id` и `attempt`, внутри спана `trace_id` и `span_id`

Vector добавляет `service`, `container`, `env`

| Событие | Уровень | Запись |
|---|---|---|
| Загрузка модели | INFO | `model loaded` с `alias` и `version` |
| Задача принята API | INFO | `task accepted` с `task_id` |
| Источник упёрся в лимит очереди | WARNING | `queue full, source waits`, одна запись на эпизод ожидания по всему источнику |
| Очередь снова принимает | INFO | `queue accepts again, source resumes` с числом отказов и временем ожидания |
| Ответ 503 | WARNING | `task rejected with 503` с причиной |
| Ошибка обработки | ERROR | `task processing failed` со стектрейсом внутри спана process: `task_id`, `attempt`, `trace_id`<br>копию того же исключения от FastStream отбрасывает фильтр |
| Перевод в DLQ | ERROR | `task moved to DLQ` |
| Graceful shutdown | INFO | `graceful shutdown started` и `finished` у app и worker, `source stopping on signal` |
| Проверки здоровья | DEBUG | `/healthz` и `/api/v1/health`, трейсов по ним нет, access log uvicorn выключен |

Секреты: форматтер маскирует пароль в любом URL вида `схема://user:pass@`, это ловит DSN в тексте исключений aio-pika и asyncpg

Текст `ValidationError` содержит входные данные, поэтому воркер заменяет его на список полей и типов ошибок

Потоки VictoriaLogs - только `service`, `level`, `env`: 3-4 сервиса × 4 уровня × 1 окружение

Поток - единица хранения, у каждого свои блоки и запись в индексе потоков

С `task_id` в потоке каждая задача стала бы отдельным потоком: 30 000 потоков за прогон по одной-две записи

Поле записи VictoriaLogs ищет по токенам внутри блоков, отдельный поток для этого не нужен

### Трейсы

```text
POST /api/v1/tasks                      source task
├─ INSERT tasks (asyncpg)               ├─ source backoff (attempt, backoff_s) × число отказов
└─ default.scoring.tasks create         └─ default.scoring.tasks create
   └─ publish ── traceparent ──┐           └─ publish ── traceparent ──┐
                               ▼                                       ▼
                 default.scoring.tasks process (task.id, messaging.delivery.attempt)
                 ├─ inference (model.alias, model.version), пул потоков
                 └─ db.save_result
                    └─ INSERT tasks (asyncpg)
```

- `traceparent` пишет в заголовки сообщения и читает из них middleware FastStream
- `run_in_executor` не копирует contextvars, поэтому воркер вызывает `score` через `contextvars.copy_context().run`, иначе inference был бы корневым спаном
- у источника свой корневой трейс на каждую задачу, пакет из 30 000 задач не собирается в один трейс
- время в очереди - промежуток между концом `publish` и началом `process`
- ошибка: у `process` статус ERROR, событие `exception`, номер попытки в `messaging.delivery.attempt`
- повторные доставки приходят с тем же `traceparent`, поэтому у «ядовитого» сообщения все попытки в одном трейсе, на последней событие `dead-lettered`
- 503: серверный спан со статусом ERROR, `record_exception` и событием `rejected with 503`
- `service.instance.id` SDK генерирует сам на каждый процесс, реплики после `--scale worker=2` различаются без отдельного окружения

Семплер задаётся `OTEL_TRACES_SAMPLER`

На стенде `parentbased_always_on`: задач десятки в секунду, на защите нужен трейс любой задачи

В проде при сотнях задач в секунду SDK остаётся на `parentbased_always_on` и отдаёт все спаны в Collector, решение принимает `tail_sampling` там: все трейсы с ошибками, медленнее порога SLO и около 5% остальных

Цена - Collector держит трейс в памяти до решения, а при нескольких Collector спаны одного трейса надо собирать в один экземпляр (`loadbalancing` по trace_id)

Head-семплер `parentbased_traceidratio` в SDK дешевле, но решает до того, как известна ошибка, и вместе с tail потерял бы часть трейсов с ошибками

### Метрики

| Метрика в Prometheus | Тип | Лейблы |
|---|---|---|
| `api_request_duration_seconds` | histogram | `route` (шаблон, не путь), `method`, `status_code` |
| `api_tasks_total` | counter | `result`: accepted, rejected, для доли 503 |
| `source_published_total`, `source_broker_rejections_total`, `source_wait_duration_seconds_total` | counter | - |
| `worker_tasks_total` | counter | `result`: ok, error, dlq |
| `worker_inference_duration_seconds` | histogram | - |
| `worker_task_latency_seconds` | histogram | - (от `created_at` до записи в БД) |
| `worker_tasks_in_progress` | gauge | - |
| `worker_redeliveries_total` | counter | - |
| `worker_queue_max_length` | gauge | `queue`, значение из конфигурации для линии лимита и алерта, без живого воркера на панели и в алерте `or on() vector(200)` |
| `process_memory_usage_bytes` | gauge | - |
| `rabbitmq_detailed_queue_messages`, `rabbitmq_detailed_queue_messages_unacked` | gauge | `queue`, `vhost` |

К каждой метрике приложения Prometheus добавляет `job` = `service.name` и `instance` = `service.instance.id`

Бакеты inference считаются от `INFERENCE_DELAY_SECONDS` с множителями 0.5, 1, 1.05, 1.1, 1.25, 1.5, 2, 3, 5, 10
- при 0.2 с это 0.1, 0.2, 0.21, 0.22, 0.25, 0.3, 0.4, 0.6, 1, 2
- быстрее задержки inference не бывает, поэтому сетка плотная сразу над ней
- бакеты OpenTelemetry по умолчанию от 0 до 10 000 рассчитаны на миллисекунды, значения около 0.2 с все попали бы в бакет (0, 5]
- ответ API - от 2.5 мс до 2.5 с, время задачи - от 0.25 до 60 с
- метрики FastStream и автоинструментации FastAPI отброшены через View: бакеты по умолчанию и дублируют свои

Оценка рядов - произведение числа значений лейблов, гистограмма даёт (бакеты + 1) + `_sum` + `_count`:

| Метрика | Расчёт | Рядов |
|---|---|---|
| `api_request_duration_seconds` | 5 маршрутов × 1 метод × 3 кода × 13 | 195 |
| `worker_inference_duration_seconds` | 2 воркера × 13 | 26 |
| `worker_task_latency_seconds` | 2 воркера × 14 | 28 |
| `worker_tasks_total` | 2 воркера × 3 результата | 6 |
| остальные метрики воркеров | 2 воркера × 4 | 8 |
| источник | 3 счётчика × 1 запуск | 3 |
| память и `target_info` | 4 процесса × 2 | 8 |
| очереди RabbitMQ | 3 метрики × 2 очереди | 6 |
| `api_tasks_total` | 2 результата | 2 |
| итого приложение и очереди | | около 280 |

Плюс агрегаты узла RabbitMQ, их число проверить `count({job="rabbitmq"})`

Перезапуск процесса даёт новый `instance`, ряды прошлого запуска уходят по retention 2 дня

Если добавить `task_id` к `worker_tasks_total`, прогон 30 000 задач даст 30 000 новых рядов, к гистограмме inference 30 000 × 13 = 390 000

Каждый такой ряд получает одну-две точки, но пару часов занимает память в head-блоке, а потом место в индексе блоков на диске до конца retention

PromQL для защиты:

```promql
sum(rate(source_published_total[1m]))                           # скорость источника
sum(rate(worker_tasks_total{result="ok"}[1m]))                  # пропускная способность воркеров
sum by (instance) (rate(worker_tasks_total{result="ok"}[1m]))   # по воркерам
histogram_quantile(0.99, sum by (le) (rate(worker_inference_duration_seconds_bucket[5m])))
sum(rate(worker_task_latency_seconds_bucket{le=~"15(\\.0)?"}[5m]))
  / sum(rate(worker_task_latency_seconds_count[5m]))            # SLO «99% задач быстрее 15 с»
```

Перцентили считаются по сумме бакетов всех воркеров `sum by (le)`, перцентили отдельных воркеров усреднять нельзя

### Алерты

| Правило | Условие | for | Почему так |
|---|---|---|---|
| Очередь заполнена больше чем на 90% | `max_over_time(глубина[30s]) / (worker_queue_max_length or on() vector(200)) > 0.9` | 1m | глубина ходит пилой 160-200: quorum-очередь после переполнения снова принимает только на 80% лимита<br>по мгновенному значению pending сбрасывался бы на каждом спаде, максимум за 30 с сглаживает пилу, `for: 1m` - «дольше минуты» из условия<br>без воркера метрика лимита пропадает, поэтому запасное 200 - `QUEUE_MAX_LENGTH` по умолчанию, при другом лимите поменять в правиле |
| В DLQ есть сообщения | глубина `*.dlq` > 0 | 30s | любое сообщение в DLQ - потерянная для пользователя задача, поэтому порог 0<br>глубина DLQ сама не колеблется, 30 с - два опроса RabbitMQ, отсекают единичный сбойный замер |

Оба правила про симптом: очередь у лимита значит, что воркеров не хватает

### Бюджет памяти

`docker stats --no-stream` 23.11, нагрузка `--profile load`, 2 воркера, в Grafana открыт дашборд, три замера подряд:

| Сервис | Лимит, МБ | Под нагрузкой, МБ |
|---|---|---|
| victorialogs | 128 | 90-93 |
| vector | 128 | 48-49 |
| otel-collector | 192 | 138 |
| jaeger | 320 | 207-212 |
| prometheus | 256 | 79-81 |
| grafana | 448 | 366-382 |
| итого | 1472 | около 950 |

Приложение в тех же замерах: app 200, worker 213 и 196, source 58, RabbitMQ 125-190 МБ

Grafana 13 запускает бэкенд каждого встроенного источника отдельным процессом, с ними было 430 из 448 МБ, поэтому лишние источники выключены через `GF_PLUGINS_DISABLE_PLUGINS`

VictoriaLogs подстраивает кэши под лимит контейнера, поэтому растёт от 30 МБ без нагрузки до 90 МБ при запросах из Grafana

`jaeger-init` (32 МБ) только меняет владельца тома и завершается

Образ VictoriaLogs собран FROM scratch, для healthcheck в него добавлен `wget` из busybox (`observability/victorialogs/Dockerfile`)

Retention везде 2 дня: VictoriaLogs `-retentionPeriod=2d`, Jaeger TTL 48h, Prometheus `--storage.tsdb.retention.time=2d`

Данные в именованных томах, у хранилищ и Grafana есть healthcheck

```bash
docker compose --profile observability --profile load up -d
docker stats --no-stream --format "table {{.Name}}\t{{.MemUsage}}"
```

### Вопросы с лекции

| Вопрос | Где смотреть |
|---|---|
| Где пачка из 6000 задач? | дашборд: глубина очереди у лимита, скорость источника равна пропускной способности, доля времени источника в ожидании<br>в логах `service:=source "source progress"` с числом опубликованных |
| Что случилось с задачей X? | VictoriaLogs `task_id:="X"`: записи app или source и worker, по ссылке `trace_id` трейс в Jaeger, в нём время в очереди и inference, номер попытки и DLQ |
| Укладываемся ли в SLO? | панель «SLO: доля задач быстрее 15 с», перцентили времени задачи и inference |
| Почему воркер упал? | `service:=worker level:=ERROR` за последние 15 минут, панель ошибок на дашборде, записи `graceful shutdown`, память воркера на дашборде |

Ядовитое сообщение с трейсом: `experiments/send_poison.py`, команда запуска в его докстринге

Если остановить Collector, приложение работает дальше: SDK держит до 2048 спанов в очереди `BatchSpanProcessor` и выбрасывает лишнее

Счётчики cumulative, поэтому после возврата Collector график продолжится с правильного значения, пропадут только точки за время простоя

Если остановить VictoriaLogs, Vector копит события в дисковом буфере 256 МБ и дошлёт их, а логи ещё лежат в json-file Docker (3 файла по 10 МБ)

## Что можно улучшить

- Повторы идут сразу; для временных сбоев лучше задержка между ними через отдельную очередь.
- Транзакция держит соединение с БД на время публикации (не дольше 1 с). Transactional outbox убрал бы эту связь, но добавил бы фоновую доставку.
- Смена модели требует перезапуска. Для обновления без простоя нужны rolling update с readiness-пробой или blue-green.
