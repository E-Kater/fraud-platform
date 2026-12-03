# fraud-platform

Учебная антифрод-платформа: поток транзакций через Kafka и Postgres,
исторические SQL-фичи, LightGBM с MLflow Registry, FastAPI-скоринг,
аналитика ClickHouse и сравнение способов инференса.

Проект развивается по шести этапам. Для проверки доступны собственный генератор
и публичный Sparkov. **Оба источника симулированные**; метрики проекта не являются
оценкой качества на реальных банковских операциях. Задача — выявление фрода
в транзакциях, а не кредитный скоринг вероятности невозврата кредита.

## Содержание

- [Архитектура и структура проекта](#architecture)
- [Подготовка окружения](#setup)
- [Неделя 1. Kafka, Pydantic и Postgres](#week-1)
- [Неделя 2. Публичный датасет Sparkov и rolling-фичи](#week-2)
- [Неделя 3. LightGBM, временной split и MLflow](#week-3)
- [Неделя 4. Docker API и проверки скоринга](#week-4)
- [Неделя 5. Нативная интеграция Kafka → ClickHouse](#week-5)
- [Неделя 6. ONNX, Triton, CUDA и бенчмарки](#week-6)
- [Конфигурация, тесты и зависимости](#operations)
- [Диагностика, остановка и ограничения](#limitations)

<a id="architecture"></a>
## Архитектура и структура проекта

```mermaid
flowchart LR
    S[Генератор синтетики] --> K[Kafka: transactions]
    P[Replay публичного Sparkov] --> KS[Kafka: transactions-sparkov]
    K --> C[Consumer + Pydantic]
    KS --> CS[Отдельный consumer + Pydantic]
    C --> PG[(Postgres: fraud_db)]
    CS --> PGS[(Postgres: fraud_sparkov)]
    PG --> F[Исторические SQL-фичи]
    PGS --> F
    F --> CSV[Отдельные CSV датасетов]
    CSV --> L[LightGBM + временной split]
    L --> M[MLflow Registry]
    M --> API[FastAPI]
    M --> O[Экспорт ONNX]
    O --> ORT[ONNX Runtime / Triton]
    ORT --> API
    D[Демо с вызовом /score] --> K
    D --> SC[Kafka: scored-transactions]
    K --> CH[ClickHouse: Kafka engine → MV → ReplacingMergeTree]
    SC --> CH
```

Consumer сохраняет исходные события. Обучение использует выгруженные исторические
фичи; `/score` принимает уже рассчитанные девять фич. Автоматический потоковый
расчёт фич и скоринг каждой Kafka-транзакции пока не реализованы. Для демонстрации
оценок в Kafka есть отдельный `scored_demo`.

| Каталог / файл | Назначение |
|---|---|
| [`src/producer/`](src/producer/) | Генерация, replay и демо-публикация оценок |
| [`src/models/`](src/models/) | Контракты исходного и оценённого события |
| [`src/consumer/main.py`](src/consumer/main.py) | Валидация и идемпотентная запись в Postgres |
| [`src/datasets/`](src/datasets/) | Загрузка, сортировка и адаптация Sparkov |
| [`sql/features.sql`](sql/features.sql) | Исторические rolling-фичи |
| [`src/features/build_dataset.py`](src/features/build_dataset.py) | Экспорт фич в CSV |
| [`src/ml/`](src/ml/) | Обучение, временной split, экспорт и адаптеры инференса |
| [`src/api/main.py`](src/api/main.py) | HTTP-скоринг и состояние модели |
| [`sql/clickhouse/`](sql/clickhouse/) | Kafka engine, MV, хранилище и аналитический SQL |
| [`config/triton/config.pbtxt`](config/triton/config.pbtxt) | CPU ONNX Runtime backend и dynamic batching |
| [`benchmarks/`](benchmarks/) | Нагрузочные тесты, профилирование и GPU-эксперименты |
| [`reports/`](reports/) | Сохранённые результаты проверок и измерений |
| [`tests/`](tests/) | Проверки контрактов, фич, ML, API и интеграций |

<a id="setup"></a>
## Подготовка окружения

Нужны Python 3.11+, [uv](https://docs.astral.sh/uv/getting-started/installation/)
и Docker с Compose v2. В `.python-version` выбран Python 3.12.
Все команды ниже выполняются из корня проекта.

При первом запуске создайте `.env`; существующий файл сохраняйте:

```bash
cp .env.example .env
uv sync --locked
docker compose up -d kafka postgres
```

`uv` создаёт `.venv` и устанавливает зависимости из `uv.lock`, включая группу `dev`.
Активация окружения не нужна. Для другого установленного интерпретатора:

```bash
uv sync --locked --python 3.11
```

Проверьте готовность инфраструктуры:

```bash
docker compose ps
docker compose logs --tail=50 kafka postgres
```

Kafka работает в KRaft-режиме из образа `apache/kafka:3.7.2`. С хоста используется
`localhost:19092`, между контейнерами — `kafka:29092`. Postgres создаёт таблицу
и индексы из [`sql/init.sql`](sql/init.sql) при первой инициализации тома.

### Сервисы и порты

| Сервис | Профиль Compose | Адрес с хоста |
|---|---|---|
| Kafka | Без профиля | `localhost:19092` |
| Postgres | Без профиля | `localhost:5432` |
| MLflow | Отдельный контейнер, запуск в неделе 3 | `http://localhost:5000` |
| Основной API | `api` | `http://localhost:8000` |
| ONNX API | `onnx` | `http://localhost:8010` |
| Sparkov API | `dataset` | `http://localhost:8020` |
| ClickHouse | `analytics` | HTTP `8123`, native protocol `9000` |
| Triton | `triton` | HTTP `8001`, gRPC `8002`, metrics `8003` |
| Контейнер py-spy | `profiling` | Порты не публикуются |

Дополнительные сервисы включаются отдельно. Для базового пути достаточно Kafka
и Postgres; MLflow и API понадобятся на следующих этапах.

<a id="week-1"></a>
## Неделя 1. Kafka, Pydantic и Postgres

### Контракт и доставка событий

[`Transaction`](src/models/transaction.py) содержит `event_id`, `user_id`,
`merchant_id`, `amount`, `currency`, `timestamp` и `is_fraud`.
UUID и datetime принимаются из JSON-строк; остальные поля валидируются строго,
неизвестные поля и NaN/Inf запрещены, сумма должна быть положительной.

`is_fraud` — исходная метка данных. `is_fraud_predicted` — отдельное решение модели;
они не взаимозаменяемы.

Consumer подтверждает Kafka offset **после commit в Postgres**. При сбое возможна
повторная доставка: `ON CONFLICT (event_id) DO NOTHING` предотвращает повторную
запись. Невалидные сообщения логируются и пропускаются с подтверждением offset.
При ошибке БД consumer завершается без подтверждения текущего сообщения.

### Запуск собственного генератора

Терминал 1 — consumer:

```bash
uv run --locked python -m src.consumer.main
```

Терминал 2 — producer:

```bash
uv run --locked python -m src.producer.generator
```

Это режим `--source synthetic` по умолчанию: бесконечный поток, случайная пауза
0.05–0.3 с, суммы 10–50000 RUB, пользователи `user_1`–`user_1000`.
Метка строится по casino/crypto merchant, крупной сумме и ночной эвристике.
`FORCE_HOUR=3` влияет на эвристику **метки**, но не переписывает фактический
`timestamp` события; SQL-фичи времени используют этот timestamp.

Для конечного прогона без искусственных пауз:

```bash
uv run --locked python -m src.producer.generator --source synthetic --limit 2000 --interval 0
```

Проверка данных:

```bash
docker compose exec -T postgres psql -U fraud -d fraud_db -c \
  "SELECT count(*) AS transactions, count(*) FILTER (WHERE is_fraud) AS fraud, avg(is_fraud::int) AS fraud_rate FROM transactions;"
```

В историческом прогоне с `FORCE_HOUR=3` получены 2258 строк и 230 фрод-событий
(10.19%). Объём и доля фрода зависят от длительности запуска и настроек генератора;
это не обязательный результат каждого прогона. Повторный запуск добавляет новые
синтетические события. Для остановки producer/consumer используйте `Ctrl+C`.

<a id="week-2"></a>
## Неделя 2. Публичный датасет Sparkov и rolling-фичи

На этом этапе выбирается источник данных, после чего применяется один и тот же
контракт событий, consumer и SQL расчёта фич.

### Два изолированных источника

| Ресурс | Собственная синтетика | Публичный Sparkov |
|---|---|---|
| Флаг producer | `--source synthetic` | `--source sparkov` |
| Kafka topic по умолчанию | `transactions` | `transactions-sparkov` |
| Postgres БД | `fraud_db` | `fraud_sparkov` |
| Валюта | RUB | USD |
| CSV фич | `data/dataset.csv` | `data/public/sparkov/features.csv` |
| Имя модели | `fraud-lightgbm` | `fraud-lightgbm-sparkov` |
| Docker API | Порт 8000 | Порт 8020 |

Отдельные БД и файлы не дают смешать историю и валюты. Идентификаторы Sparkov
дополнительно имеют отдельный namespace. Основной сценарий остаётся доступен.

### Происхождение и загрузка Sparkov

Используется [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection)
Kartik Shenoy, версия 1, лицензия CC0: Public Domain. Данные созданы
[Sparkov Data Generation](https://github.com/namebrandon/Sparkov_Data_Generation).
В них есть повторяющиеся карты, merchant, суммы, время и фрод-метки, поэтому
можно проверить историю пользователей без выдумывания отсутствующих полей.

Полный набор уже скачан в локальный проект. Для новой копии или проверки кеша:

```bash
uv run --locked python -m src.datasets.download
```

Команда загружает официальный архив около 212 МБ без Kaggle token, проверяет
версию и закреплённые SHA-256 исходных CSV. Каталог `data/` исключён из Git;
в репозитории есть [паспорт источника](datasets/sparkov/source.json).

| Файл в `data/public/sparkov/` | Назначение | Строк | Фрод | Fraud rate |
|---|---|---:|---:|---:|
| `fraudTrain.csv` | Полный исходный train | 1296675 | 7506 | 0.5789% |
| `fraudTest.csv` | Полный исходный final test | 555719 | 2145 | 0.3860% |
| `train.csv` | Отсортированная проекция train для replay | 1296675 | 7506 | 0.5789% |
| `test.csv` | Отсортированная проекция final test | 555719 | 2145 | 0.3860% |

Исходный train не везде хронологичен. Подготовка сортирует полную проекцию
по `trans_date_trans_time, trans_num` через SQLite на диске, без загрузки всего
файла в RAM, балансировки классов или отбора строк по метке. Оригиналы сохраняются.
Повторная загрузка проверяет кеш и не скачивает корректные файлы заново.

### Адаптация в контракт платформы

| Поле | Преобразование Sparkov |
|---|---|
| `event_id` | Детерминированный UUIDv5 от `trans_num`, отдельный namespace |
| `user_id` | `sparkov:` + SHA-256 от `cc_num`; номер карты не отправляется |
| `merchant_id` | `sparkov:` + исходный `merchant` |
| `amount` | Исходный `amt`, без пересчёта суммы |
| `currency` | USD — явная договорённость адаптера для этого набора |
| `timestamp` | `trans_date_trans_time`, наивные часы источника интерпретируются как UTC |
| `is_fraud` | Исходная метка 0/1, без эвристик нашего генератора |

Часовой пояс источника не восстанавливается. `unix_time` не используется:
его эпоха расходится с календарной колонкой. Исторические даты и интервалы
сохраняются; `FORCE_HOUR` на replay не влияет. Kafka key — user_id, чтобы события
одной карты сохраняли порядок в partition. Повторный replay создаёт те же event_id.

### Replay через Kafka и Postgres

Создайте отдельную БД с той же схемой и отдельный топик:

```bash
uv run --locked python -m src.datasets.setup
```

Setup не очищает данные. Нужен пользователь Postgres с правом CREATE DATABASE;
стандартный `fraud` из Compose подходит.

Терминал 1 — отдельный consumer:

```bash
DATABASE_URL=postgresql+asyncpg://fraud:fraud@localhost:5432/fraud_sparkov \
KAFKA_TOPIC=transactions-sparkov KAFKA_GROUP_ID=fraud-sparkov-v1 \
  uv run --locked python -m src.consumer.main
```

Терминал 2 — первые 20 тысяч событий:

```bash
uv run --locked python -m src.producer.generator --source sparkov --limit 20000
```

Replay завершается по лимиту или концу CSV; по умолчанию искусственной паузы нет.
Доступны `--interval`, `--dataset-path` и `--topic`. Чтобы отправить весь train,
уберите `--limit`; обработка полного набора потребует существенно больше времени.

Дождитесь сохранения сообщений и проверьте результат:

```bash
docker compose exec -T postgres psql -U fraud -d fraud_sparkov -c \
  "SELECT count(*) AS transactions, count(*) FILTER (WHERE is_fraud) AS fraud, min(timestamp), max(timestamp) FROM transactions;"
```

На чистой БД для этого префикса ожидаются 20000 строк, 150 фрод-событий,
период 1–13 января 2019. Повторите replay: число строк не увеличится.
Если в отдельную БД уже загружен больший объём, общий count будет больше.

Официальный `test.csv` сохраняйте для отдельной финальной оценки. Описанный
проверочный прогон использует только префикс исходного train.

### Построение датасета фич

Для собственной синтетики:

```bash
uv run --locked python -m src.features.build_dataset
```

Для Sparkov — отдельная БД и отдельный выходной файл:

```bash
DATABASE_URL=postgresql+asyncpg://fraud:fraud@localhost:5432/fraud_sparkov \
  uv run --locked python -m src.features.build_dataset --output data/public/sparkov/features.csv
```

Экспорт использует [`sql/features.sql`](sql/features.sql). При пустой таблице
или NaN/NULL/Inf в фичах новый CSV не публикуется, прежний файл сохраняется.
Метаданные CSV: `event_id`, `user_id`, `merchant_id`, `timestamp`, `is_fraud`.
Девять признаков модели имеют фиксированный порядок:

| Фича | Смысл |
|---|---|
| `amount` | Сумма текущего события |
| `tx_count_1h` | Число предыдущих событий пользователя за час |
| `tx_sum_1h` | Сумма предыдущих событий за час |
| `tx_sum_24h` | Сумма предыдущих событий за 24 часа |
| `tx_count_24h` | Число предыдущих событий за 24 часа |
| `avg_amount_7d` | Средняя сумма предыдущих событий за 168 часов |
| `is_new_merchant` | Merchant ранее не встречался у этого пользователя |
| `hour_of_day` | Час события в UTC, 0–23 |
| `day_of_week` | День недели в UTC, 0–6, воскресенье = 0 |

### Временные окна и защита от leakage

`RANGE` задаёт окно по реальному времени, а не по числу строк. `EXCLUDE GROUP`
исключает текущее событие и все события с тем же timestamp. `is_new_merchant`
проверяет только записи с `past.timestamp < tx.timestamp`, включая историю
старше семи дней. Чужие пользователи не участвуют в агрегатах.

Для первой транзакции rolling-агрегаты равны нулю, `is_new_merchant = 1`.
Метка `is_fraud` в расчёте фич не используется. В проверенном Sparkov-прогоне
получены все 20000 строк фич; у 2237 строк (11.185%) есть история за предыдущий час.
Доля `is_new_merchant = 1` — 97.685%. Эти доли зависят от выбранного источника и периода.

<a id="week-3"></a>
## Неделя 3. LightGBM, временной split и MLflow

### Запуск MLflow

Если контейнер ещё не создан:

```bash
docker run -d --name fraud-mlflow -p 5000:5000 \
  -v fraud-platform_mlflow_data:/mlflow \
  ghcr.io/mlflow/mlflow:v2.16.2 \
  mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:////mlflow/mlflow.db \
  --serve-artifacts --default-artifact-root mlflow-artifacts:/ \
  --artifacts-destination /mlflow/artifacts
```

Для уже существующего контейнера:

```bash
docker start fraud-mlflow
```

UI: http://localhost:5000. Перед обучением проверьте доступность:

```bash
curl --fail http://localhost:5000/health
```

### Обучение двух сценариев

Собственная синтетика:

```bash
uv run --locked python -m src.ml.train
```

Sparkov:

```bash
uv run --locked python -m src.ml.train \
  --dataset data/public/sparkov/features.csv --model-name fraud-lightgbm-sparkov
```

Используется LightGBM: 200 деревьев, learning rate 0.05, max depth 4,
num leaves 15, random state 42. `scale_pos_weight` считается только по train.
Модель, параметры и метрики сохраняются в MLflow; имена experiment и модели
совпадают с выбранным `--model-name`. Обучение само не переводит модель в Staging.

### Временной train/test split

CSV обязан содержать timestamp с часовым поясом. Загрузчик переводит время в UTC,
сортирует события и выделяет последние примерно 20% в test. Если граница попала
в группу одинаковых timestamps, вся группа переносится в test:

```text
max(train.timestamp) < min(test.timestamp)
```

Перемешивания и стратификации нет. Если в одной выборке остался только один класс,
обучение останавливается с ошибкой. Timestamp служит для разделения, а не как фича.
MLflow сохраняет стратегию, размеры, фактическую долю test и временные границы.

Один пользователь может присутствовать в обеих выборках: проверяется будущее
поведение существующих пользователей. Test-фичи используют только уже произошедшие
события, включая более раннюю часть test-периода, без их меток. Это соответствует
последовательному online-сценарию. Качество на полностью новых пользователях требует
отдельного группового теста; при задержке меток может понадобиться временной gap.
Подбор параметров и порога требует отдельного validation или walk-forward,
а финальный test должен оставаться отложенным.

### Проверенные метрики

| Данные | Всего строк | Train / test | PR-AUC¹ | ROC-AUC | Recall@FPR≤1% |
|---|---:|---:|---:|---:|---:|
| Собственная синтетика, локальный временной прогон | 2258 | 1806 / 452 | 0.2929 | 0.8015 | 0.0000 |
| Первые 20000 событий Sparkov train | 20000 | 16000 / 4000 | **0.7289** | **0.9662** | **0.7234** |

¹ В коде PR-AUC рассчитывается как `average_precision_score`.

Для Sparkov в train 103 фрод-события, в test — 47. Последнее время train:
`2019-01-10T11:59:20Z`; первое время test: `2019-01-10T12:00:17Z`.
Recall@FPR≤1% = **72.34%**, то есть 34 из 47 фрод-событий на тестовой кривой.
Состав данных и проверка всей цепочки сохранены в
[`reports/datasets/sparkov.json`](reports/datasets/sparkov.json).

Это разные датасеты и периоды, поэтому рост метрик между строками таблицы нельзя
приписывать улучшению одного алгоритма. Sparkov-результат относится к небольшому
временному срезу опубликованной симуляции, а не ко всему официальному final test.
Локальная синтетика охватывает лишь несколько минут и не проверяет длительный drift.

### Recall@FPR и порог API — разные оценки

Recall — доля найденного фрода среди всех фрод-событий. FPR — доля ложных
срабатываний среди нормальных транзакций. `recall_at_fpr_1pct` описывает точку
тестовой кривой при FPR≤1%; найденный на test порог не переносится в API.

Для Sparkov при **фиксированном API-пороге 0.5** на тех же 4000 событиях:

| Показатель | Значение |
|---|---:|
| Recall | **59.57%** — 28 из 47 |
| FPR | **0.304%** — 12 из 3953 нормальных событий |
| Recall@FPR≤1% на тестовой кривой | **72.34%** — 34 из 47 |

Порог 0.5 демонстрационный, его оптимальность не заявляется. Для рабочей настройки
нужно выбрать допустимый FPR/стоимость ошибок на validation и проверить на test.

<details>
<summary>Исторические эксперименты со случайным разбиением</summary>

Ранние версии оценивались случайным holdout. Эти значения сохранены как история
экспериментов и не подтверждают качество на будущем временном периоде.

| Версия `fraud-lightgbm` | Строк | Fraud rate | PR-AUC | ROC-AUC | Recall@FPR≤1% |
|---|---:|---:|---:|---:|---:|
| 1 | 541 | 0.0425 | 0.2365 | 0.8846 | 0.0000 |
| 2 | 5174 | 0.0417 | 0.0715 | 0.5946 | 0.0465 |
| 3 | 2750 | 0.0313 | 0.0617 | 0.6170 | 0.0000 |
| 4 | 5042 | 0.0329 | 0.0538 | 0.5892 | 0.0000 |
| 5 | 2258 | 0.1019 | 0.2561 | 0.8127 | 0.0220 |

Метрики старых Registry-версий не меняются задним числом. Версии, обученные
на разных выборках, нельзя использовать как чистое сравнение алгоритмов.

</details>

### Выбор версии и локальный API

Номер версии берётся из логов обучения. Следующие значения — примеры;
подставьте фактически зарегистрированную версию нужной модели:

```bash
uv run --locked python scripts/promote_model.py --name fraud-lightgbm --version 6
uv run --locked python scripts/promote_model.py --name fraud-lightgbm-sparkov --version 1
```

По умолчанию выбирается Staging; доступен `--stage Production`. Предыдущие версии
архивируются только внутри указанного имени модели. Запускайте нужную команду,
а не обе, если проверяете один сценарий. Без флагов сохранено прежнее поведение
скрипта: `fraud-lightgbm`, версия 6, Staging; для воспроизводимости указывайте явно.

Локальный основной API:

```bash
uv run --locked uvicorn src.api.main:app --reload --port 8000
```

Локальный Sparkov API:

```bash
MODEL_NAME=fraud-lightgbm-sparkov \
  uv run --locked uvicorn src.api.main:app --port 8020
```

Для загрузки из Registry не задавайте `MODEL_ARTIFACT_DIR`: эта переменная
переключает API на локальный bundle инференса из недели 6.

<a id="week-4"></a>
## Неделя 4. Docker API и проверки скоринга

Запускайте MLflow до API. Модель нужного имени должна находиться в Staging.

```bash
# Основная модель, порт 8000
docker compose --profile api up -d --build api

# Отдельная Sparkov-модель, порт 8020
docker compose --profile dataset up -d --build api-sparkov
```

Оба сервиса используют [`Dockerfile`](Dockerfile): зависимости устанавливаются
в builder, runtime запускается от пользователя `app`. В runtime установлен
`libgomp1`, импорт LightGBM проверяется при сборке. Из контейнера MLflow доступен
по `host.docker.internal:5000`; в Compose настроен `host-gateway`.

### HTTP-контракт

| Endpoint | Поведение |
|---|---|
| `GET /health` | Статус процесса и флаг `model_loaded` |
| `GET /metadata` | Backend, версия модели, порядок фич и максимальный batch |
| `POST /score` | Девять фич → `risk_score`, `is_fraud_predicted`, `model_version` |
| `POST /score/batch` | 1–256 объектов фич → `predictions` в исходном порядке |

`/score` не принимает сырую транзакцию вместо фич. Невалидные поля дают 422;
при недоступной модели или ошибке инференса возвращается 503. В ответ добавляется
`X-Request-ID`, тот же идентификатор используется в логах.

Проверка основного API:

```bash
curl --fail http://localhost:8000/health
curl --fail http://localhost:8000/metadata
curl --fail http://localhost:8000/score -H 'Content-Type: application/json' \
  -d '{"amount":49000,"tx_count_1h":0,"tx_sum_1h":0,"tx_sum_24h":0,"tx_count_24h":0,"avg_amount_7d":0,"is_new_merchant":1,"hour_of_day":3,"day_of_week":2}'
```

Проверка Sparkov на примере реально рассчитанных фич из отложенной выборки:

```bash
curl --fail http://localhost:8020/health
curl --fail http://localhost:8020/score -H 'Content-Type: application/json' \
  --data-binary @datasets/sparkov/score-example.json
```

Ожидается `model_loaded: true`, затем HTTP 200 и версия выбранной модели.
Конкретный score зависит от версии; ожидания демо-модели нельзя переносить
на Sparkov. В проверенном Sparkov-прогоне 20 single-запросов совпали по вероятностям
с зарегистрированной моделью, batch вернул те же результаты.

### Проверки контейнера и загрузки модели

```bash
uv run --locked pytest -m docker tests/test_api_docker.py -v -rs
docker compose logs --tail=50 api api-sparkov
```

Тесты `test_api_docker.py` относятся к эталонным кейсам основной демо-модели.
Если API недоступен, они пропускаются; это не подтверждает работоспособность.

`/health` возвращает 200 и при `model_loaded: false`: Docker-статус `healthy`
проверяет доступность процесса. Загрузка модели выполняется при старте. Если
MLflow запустился позже, восстановите его доступность и перезапустите нужный API:

```bash
docker compose restart api
docker compose --profile dataset restart api-sparkov
```

<a id="week-5"></a>
## Неделя 5. Нативная интеграция Kafka → ClickHouse

### Почему ClickHouse, а не Postgres

Postgres остаётся операционным хранилищем: транзакции, уникальность event_id,
история пользователя и выгрузка фич. ClickHouse получает независимую аналитическую
копию потока для группировок по merchant, перцентилей риска и временных агрегатов.

| Задача | Postgres | ClickHouse |
|---|---|---|
| Получение Kafka-событий | Python consumer | Kafka engine + Materialized View |
| Повторная доставка | PK + `ON CONFLICT` при записи | `ReplacingMergeTree` и чтение с `FINAL` |
| Чтение | История пользователя, точечные обращения | Колоночные сканирования и агрегаты |
| Роль | Операционные данные | Аналитика, отделённая от основной БД |

На учебном объёме Postgres справился бы и с этими запросами. Отдельный OLAP-контур
демонстрирует архитектуру для роста аналитической нагрузки; сравнительного
нагрузочного теста Postgres против ClickHouse пока нет.

### Запуск и проверка потока

```bash
docker compose --profile analytics up -d --wait clickhouse
curl --fail -u fraud:fraud http://localhost:8123/ping
```

ClickHouse закреплён на версии `25.8.33.6`, данные сохраняются в `clickhouse_data`.
Перед запуском `kafka-init` создаёт `transactions` и `scored-transactions` через
`--if-not-exists`. Новые топики получают 3 partition и replication factor 1;
у существующих топиков partition не меняются.

[`001_init.sql`](sql/clickhouse/001_init.sql) создаёт цепочку:

```text
transactions + scored-transactions
  → fraud.transactions_kafka (ENGINE Kafka)
  → fraud.transactions_mv
  → fraud.transactions (ReplacingMergeTree)
```

Группа `clickhouse-fraud-v1` независима от Postgres consumer. При отсутствии
сохранённых offsets чтение начинается с earliest в пределах Kafka retention.
Обычный producer уже заполняет этот контур. Изолированный `transactions-sparkov`
в текущую Kafka-таблицу ClickHouse не включён.

### Данные с оценками и дедупликация

У raw-события нет оценки: `risk_score`, `is_fraud_predicted`, `model_version`
в ClickHouse равны NULL, `event_version = 0`. Оценённое событие сохраняет event_id
и получает версию ≥1. `ReplacingMergeTree(event_version) ORDER BY event_id`
оставляет максимальную версию, поэтому поздний raw-повтор не заменяет оценку.
Повтор одной версии должен содержать те же бизнес-поля; при перескоринге версия растёт.

Merge выполняется асинхронно. Все аналитические запросы используют `FINAL`, чтобы
повторы не завышали агрегаты до слияния. `OPTIMIZE FINAL` для корректности не нужен.
Таблица не разбивается по времени: исправление timestamp не разносит один event_id
по разным partition. Цена — слабое отсечение по времени при больших объёмах;
для роста понадобится отдельно спроектировать ключи, партиции и витрины.

При работающем основном API с `model_loaded: true`:

```bash
uv run --locked python -m src.producer.scored_demo --count 120
```

Демо получает реальные оценки `/score` для 120 синтетических событий без истории,
публикует raw и scored версии и повторяет каждую десятую оценку. Всего 252 сообщения
должны дать 120 уникальных событий, дополнительно к уже существующим данным.
Время демо сдвигается на 0–11 минут назад для заполнения аналитического окна.
Этот сценарий не является автоматическим online-скорером обычного producer.

### Три аналитических запроса

Окна считаются по времени события в UTC; будущие события исключены.
Raw-события без оценок входят в count/min, но не в p99 и модельные срабатывания.

| Запрос | Результат |
|---|---|
| [`top_merchants.sql`](sql/clickhouse/top_merchants.sql) | Top-10 merchant по `is_fraud_predicted` за 15 минут |
| [`risk_quantile.sql`](sql/clickhouse/risk_quantile.sql) | p99 риска за час; `quantileOrNull(0.99)` возвращает NULL при отсутствии оценок |
| [`count_per_minute.sql`](sql/clickhouse/count_per_minute.sql) | События, оценки и срабатывания по минутам, включая пустые минуты |

```bash
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud < sql/clickhouse/top_merchants.sql
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud < sql/clickhouse/risk_quantile.sql
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud < sql/clickhouse/count_per_minute.sql
```

`quantile` — приближённая оценка. SQL Play: http://localhost:8123/play,
локальные user/password — `fraud` / `fraud`.

Ошибки разбора записываются в `system.dead_letter_queue` с сообщением и offset;
следующие события продолжают обрабатываться. Таблица появляется после первой
ошибки; автоматического replay из неё нет. Это журнал парсинга, а не замена
бизнес-валидации Pydantic.

```bash
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud \
  --query "SELECT database, table, exceptions.text FROM system.kafka_consumers FORMAT Vertical"
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud \
  --query "SELECT event_time, kafka_topic_name, kafka_offset, error FROM system.dead_letter_queue ORDER BY event_time DESC LIMIT 10 FORMAT Vertical"
```

Не читайте `fraud.transactions_kafka` аналитическими SELECT: это транспорт,
чтение которого потребляет сообщения. Перезапуск ClickHouse не сбрасывает offsets.
Изменение DDL-файла не изменяет существующие таблицы; нужны явные миграции.

<a id="week-6"></a>
## Неделя 6. ONNX, Triton, CUDA и бенчмарки

### Экспорт LightGBM в ONNX

```bash
uv sync --locked --extra inference --group benchmark
uv run --locked --extra inference python -m src.ml.export_onnx --version 6
```

Подставьте существующую immutable-версию `fraud-lightgbm`. CLI экспортёра сейчас
работает именно с этим именем Registry; отдельный экспорт Sparkov-модели этим
CLI не реализован. CatBoost в проекте не используется.

В `artifacts/inference/` сохраняются `lightgbm.txt`, `model.onnx`, `manifest.json`,
`inputs.json` и Triton model repository. Вход — `features: float32[N,9]`, выход —
`probabilities: float32[N,2]`. `zipmap=False` убирает словари вероятностей;
неиспользуемый label output исключён для совместимости batching с Triton.

Экспорт проверяет структуру ONNX, вероятности на указанном CSV и batch 1/32/256
с `rtol=1e-5`, `atol=1e-6`, а также совпадение решений при пороге 0.5.
Ошибка останавливает экспорт. Manifest фиксирует версию, классы, порядок фич,
версии пакетов и SHA-256; при загрузке bundle проверяются контрольные суммы.
Численная эквивалентность на проверенной выборке не заменяет оценку качества модели.

### Backend API и batching

```bash
INFERENCE_BACKEND=onnx MODEL_ARTIFACT_DIR=artifacts/inference INFERENCE_THREADS=1 \
  uv run --locked --extra inference uvicorn src.api.main:app --host 127.0.0.1 --port 8010
```

Для native baseline укажите `INFERENCE_BACKEND=lightgbm` с тем же bundle.
Для Docker ONNX API:

```bash
docker compose --profile onnx up -d --build api-onnx
curl --fail http://localhost:8010/health
curl --fail http://localhost:8010/metadata
uv run --locked --extra inference pytest -m docker tests/test_onnx_docker.py -v -rs
```

`POST /score/batch` принимает `{"transactions": [<поля /score>, ...]}` и возвращает
`{"predictions": [...]}`. Пакет выполняется одним вызовом модели, порядок сохраняется.
Ошибка выбранного backend не вызывает скрытый fallback на LightGBM.

### Воспроизводимый CPU-бенчмарк

Текущий пересчёт использует **отдельную синтетическую benchmark-модель**:
10000 строк с seed 42, 8000 для обучения и 2000 для проверки эквивалентности,
из которых 256 строк выбираются для нагрузки. Это не Sparkov и не оценка качества
Registry-модели. Артефакты лежат в `artifacts/week6/`; MLflow для этого прогона не нужен.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
  uv run --locked --extra inference --group benchmark python -m benchmarks.run --prepare
```

Runner запускает production FastAPI на свободном loopback-порту с одним worker.
Используется httpx с переиспользованием соединений, закрытый цикл, 1/8 клиентов,
batch 1/32, 3 с прогрева и 10 с измерения, по три повтора. Порядок backend чередуется.
CPU-инференс использует один поток. HTTP-статус, версия и число предсказаний проверяются.
Остановка runner завершает только его собственный API-процесс.

p99 вычисляется из наносекундных таймингов; в сводке — медианы p99 отдельных
повторов. Throughput = успешные запросы × batch / фактическое время измерения.
p99 batch относится ко всему запросу, его нельзя делить на размер batch и считать
задержкой отдельного запроса. Время накопления готового пакета тест не учитывает.

Проверенный прогон: Intel Core Ultra 9 275HX, Linux x86_64, Python 3.12.3,
330639 успешных HTTP-запросов в 24 CPU-сценариях.

| Клиенты | Batch | p99 LightGBM, мс | p99 ONNX, мс | LightGBM, tx/s | ONNX, tx/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1.247 | 1.346 | 1626 | 1664 |
| 1 | 32 | 1.601 | 1.622 | 34119 | 32118 |
| 8 | 1 | 18.092 | 18.598 | 1512 | 1571 |
| 8 | 32 | 18.661 | 18.569 | 41036 | 43030 |

Прямой вызов адаптера модели без HTTP, включая преобразование входа:

| Batch | p99 LightGBM, мс | p99 ONNX, мс | LightGBM, tx/s | ONNX, tx/s |
|---:|---:|---:|---:|---:|
| 1 | 0.0277 | 0.0107 | 53878 | 146789 |
| 32 | 0.1532 | 0.1063 | 229475 | 322800 |

ONNX снизил p99 прямого вызова на 61% и 31%. Выигрыш HTTP-p99 неубедителен:
он уменьшился только в одном сценарии, примерно на 0.5%. Основной выигрыш
throughput даёт batching. Рост хвостов при восьми клиентах требует отдельного
профилирования API и генератора нагрузки; тест не устанавливает причину.

Закрытый цикл на одном хосте не доказывает SLO при фиксированном внешнем потоке.
Для capacity planning нужны отдельный генератор, контролируемая интенсивность
и более длинные прогоны. Синтетическая модель и короткие измерения ограничивают
переносимость результатов. Первичные тайминги/логи сохраняются в игнорируемом
`reports/week6/raw/`; без этих файлов пересчитать перцентили из JSON-сводок нельзя.

[Таблицы и интерпретация](reports/week6/summary.md) ·
[Отдельные CPU-прогоны и хеши](reports/week6/results.json)

![HTTP throughput](reports/week6/throughput.svg)

### Triton: конфигурация и фактический эксперимент

Compose использует Triton `25.08-py3` для Linux amd64 с нативным ONNX Runtime backend.
В конфигурации заданы `KIND_CPU`, одна instance, один поток, max batch 256,
preferred batches 8/32/128 и ожидание очереди до 1000 мкс.

После экспорта Registry-модели:

```bash
docker compose --profile triton up -d --wait triton
curl --fail http://localhost:8001/v2/health/ready
curl --fail http://localhost:8001/v2/models/fraud_lightgbm/versions/6/ready
```

В URL также подставляется фактически экспортированная версия. API-прокси:

```bash
INFERENCE_BACKEND=triton MODEL_ARTIFACT_DIR=artifacts/inference TRITON_URL=http://localhost:8001 \
  uv run --locked --extra inference uvicorn src.api.main:app --port 8010
```

Для benchmark bundle можно выбрать repository явно:

```bash
TRITON_MODEL_REPOSITORY=./artifacts/week6/model_repository \
  docker compose --profile triton up -d --wait triton
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
  uv run --locked --extra inference --group benchmark python -m benchmarks.run \
  --backends lightgbm onnx triton
```

Сохранённые измерения Triton относятся к **другому варианту**: автономному
Triton 2.51.0 из `nvidia-pytriton` с Python backend и ONNX Runtime 1.32.0 CPU.
Для нативного backend Compose 25.08 измерений пока нет.

```bash
uv pip install --no-deps --target /tmp/fraud-week6-triton nvidia-pytriton==0.7.0
uv pip install --no-deps --target /tmp/fraud-week6-triton-numpy numpy==1.26.4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
  uv run --locked --extra inference --group benchmark python -m benchmarks.triton_python \
  --distribution /tmp/fraud-week6-triton --backend-numpy /tmp/fraud-week6-triton-numpy
```

Этот вариант проверил parity на batch 1/32/256 и обработал 68277 успешных
HTTP-запросов. При восьми клиентах и batch 32: p99 **32.09 мс**, throughput
**21006 tx/s**, против 18.57 мс и 43030 tx/s у локального ONNX API.
Сервер зарегистрировал объединённые batch 64/96/128/160, но дополнительные
HTTP V2, Python backend и очередь не окупились в этом сценарии.
Это не вывод о производительности всех конфигураций Triton.

[Отчёт Triton Python](reports/week6/triton_python/summary.md) ·
[Статистика сервера](reports/week6/triton_python/server_stats.json)

### Профилирование CPU и памяти

Профили снимаются отдельно от нагрузочного прогона:

```bash
for backend in lightgbm onnx onnx-nodes; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --locked --extra inference --group benchmark python -m benchmarks.profile "$backend"
done
```

Текущий RSS-профиль использует psutil с интервалом 5 мс, включая загрузку модели
и пять секунд работы с batch 32. Прирост RSS: LightGBM **8.52 MiB**, ONNX
**12.55 MiB**. Это память отдельного процесса, не всей системы и не доказательство
отсутствия утечки. [LightGBM RSS](reports/week6/memory_lightgbm.json),
[ONNX RSS](reports/week6/memory_onnx.json).

Для py-spy на Linux:

```bash
for backend in lightgbm onnx; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --locked --extra inference --group benchmark py-spy record \
    --output "reports/week6/pyspy_${backend}.svg" -- \
    .venv/bin/python -m benchmarks.profile "$backend"
done
```

[Flamegraph LightGBM](reports/week6/pyspy_lightgbm.svg) ·
[Flamegraph ONNX](reports/week6/pyspy_onnx.svg) ·
[Назначение ONNX-операторов](reports/week6/ort_nodes.json)

Графы включают запуск Python и импорт библиотек. Python sampling не раскрывает
полностью нативный C++ kernel; назначение операторов проверяется отдельным ORT trace.
Для запуска py-spy в Docker есть профиль `profiling`; текущий benchmark bundle
нужно смонтировать в путь, который использует runner:

```bash
docker compose --profile profiling build profiler
docker compose --profile profiling run --rm --no-deps \
  -e WEEK6_REPORT_DIR=/reports \
  -v "$PWD/artifacts/week6:/app/artifacts/week6:ro" \
  profiler record --output /reports/pyspy_onnx.svg -- python -m benchmarks.profile onnx
```

### ONNX Runtime с CUDA provider

Отдельный эксперимент использовал ONNX Runtime **1.23.2**: CPU-only сравнивается
с CPU/CUDA той же версии на одинаковых массивах, отдельно от основного ORT 1.32.0.

```bash
uv pip install --no-deps --target /tmp/fraud-week6-ort-cuda --index-url https://pypi.org/simple \
  onnxruntime-gpu==1.23.2 nvidia-cudnn-cu12==9.28.1.4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tmp/fraud-week6-ort-cuda \
  LD_LIBRARY_PATH=/usr/local/cuda/lib64:/tmp/fraud-week6-ort-cuda/nvidia/cudnn/lib \
  .venv/bin/python -m benchmarks.profile cuda
```

| Batch | CPU-only p99, мс | CPU/CUDA p99, мс | CPU-only, tx/s | CPU/CUDA, tx/s |
|---:|---:|---:|---:|---:|
| 1 | 0.0068 | 0.0180 | 165801 | 60221 |
| 32 | 0.1039 | 0.1154 | 328221 | 293940 |

`TreeEnsembleClassifier` остался на CPU, на GPU выполнялись `Mul` и перенос данных.
Подключение CUDA EP замедлило этот сценарий; наличие provider само по себе
не доказывает GPU-инференс дерева. [Профиль и повторы](reports/week6/cuda.json).

### Прямой GPU-инференс nvForest

Тот же `lightgbm.txt` загружен в nvForest на RTX 5080 Laptop GPU.
Время включает преобразование Python-входа, передачу на GPU и возврат результата
на CPU. Три повтора на batch; на 256 проверочных строках решения совпали,
максимальная разница вероятностей — 4.44×10⁻¹⁶.

```bash
uv pip install --target /tmp/fraud-week6-forest --index-url https://pypi.org/simple \
  nvforest-cu12==26.10.0 cupy-cuda12x==14.2.0
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_PATH=/usr/local/cuda \
  LD_LIBRARY_PATH=/usr/local/cuda/lib64 PYTHONPATH=/tmp/fraud-week6-forest \
  .venv/bin/python -m benchmarks.forest
```

Измеренный хост использовал CUDA Toolkit 12.9; пути и совместимость CUDA-библиотек
нужно согласовать с Linux/GPU-окружением. GPU-пакеты этих экспериментов ставятся
в отдельные каталоги `/tmp`, не входят в основной `uv.lock` и не требуются для CPU API.

| Batch | p99, мс | Транзакций/с |
|---:|---:|---:|
| 1 | 0.0824 | 12595 |
| 32 | 0.1021 | 330454 |
| 256 | 0.1484 | 1789597 |

Single-запрос здесь медленнее CPU ONNX, при batch 32 результаты близки.
Для batch 256 нет CPU-бейзлайна того же размера, поэтому относительное ускорение
GPU не установлено. [Отдельные повторы nvForest](reports/week6/nvforest.json).

<a id="operations"></a>
## Конфигурация, тесты и зависимости

### Основные переменные

Значения по умолчанию приведены в [`.env.example`](.env.example).
Переменные в `environment` Compose задаются отдельно: изменение `.env` приложения
не заменяет жёстко заданные значения сервиса.

| Переменная | Назначение / значение по умолчанию |
|---|---|
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:19092` с хоста |
| `KAFKA_TOPIC` | Raw-топик producer/consumer, `transactions` |
| `KAFKA_DATASET_TOPIC` | Топик replay Sparkov, `transactions-sparkov` |
| `KAFKA_GROUP_ID` | Группа Postgres consumer, `fraud-scorer-v1` |
| `DATABASE_URL` | Подключение SQLAlchemy/asyncpg, БД `fraud_db` |
| `MLFLOW_TRACKING_URI` | Tracking и Registry, `http://localhost:5000` |
| `MODEL_NAME` | Имя Registry-модели API, `fraud-lightgbm` |
| `MODEL_STAGE` | `Staging` или `Production` |
| `FRAUD_THRESHOLD` | Фиксированный порог API, `0.5` |
| `FORCE_HOUR` | Час только для эвристики метки собственной синтетики |
| `INFERENCE_BACKEND` | `lightgbm`, `onnx` или `triton` |
| `MODEL_ARTIFACT_DIR` | Локальный bundle; без него LightGBM загружается из Registry |
| `INFERENCE_THREADS` | Потоки локального bundle, `1` |
| `TRITON_URL` | HTTP V2 Triton, `http://localhost:8001` |
| `SCORING_API_URL` | API для `scored_demo`, `http://localhost:8000` |
| `KAFKA_SCORED_TOPIC` | `scored-transactions` |
| `CLICKHOUSE_URL`, `CLICKHOUSE_USER`, `CLICKHOUSE_PASSWORD` | Клиентские подключения к локальному ClickHouse |

### Проверки

```bash
# Основные тесты, mypy и lint
uv run --locked pytest
uv run --locked mypy --strict src/
uv run --locked ruff check src/ benchmarks/

# Реальный ONNX-экспорт и API с локальным bundle
uv run --locked --extra inference pytest

# Интеграции с уже запущенными сервисами
uv run --locked --extra inference pytest -m docker -v -rs
```

Обычный pytest исключает маркер `docker`. Опциональные ONNX-тесты требуют extra
`inference`; недоступные сервисы могут приводить к skip, проверяйте `-rs`.
SQL-граничные случаи в `test_sql_features_manual` отмечены как ручная проверка.
Полный replay Sparkov и проверка Docker API зафиксированы в отчёте отдельно.

| Набор | Проверяет |
|---|---|
| `test_transaction.py`, `test_sparkov.py` | Контракт, адаптацию, исходные метки, сортировку, стабильные IDs и режим синтетики |
| `test_features.py` | Экспорт CSV, порядок колонок, обработку пустых/невалидных данных |
| `test_train.py` | Временной split, границы timestamp, метрики и регистрацию |
| `test_api.py` | Валидацию, 503, порядок фич, порог, batch и выбор Registry-модели |
| `test_onnx.py`, `test_triton_client.py` | Parity экспорта, целостность bundle и протокол V2 |
| `test_api_docker.py`, `test_onnx_docker.py` | Работающие контейнеры основного/ONNX API |
| `test_clickhouse_docker.py` | Kafka → MV → ClickHouse, повторы/версии, DLQ и три SQL-запроса |

### Управление зависимостями

Основные зависимости — `[project.dependencies]`, разработка — группа `dev`,
ONNX — extra `inference`, измерения и профилирование — группа `benchmark`.
Группа `benchmark` также содержит Locust и memory-profiler; текущий HTTP-runner
использует httpx, а RSS-скрипт — psutil. `.venv` не хранится в Git.

```bash
uv add PACKAGE_NAME
uv add --dev PACKAGE_NAME
uv lock --upgrade-package PACKAGE_NAME
uv sync --locked
uv sync --locked --no-dev
```

Зависимости и lock используют зеркало [TUNA](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/).
При тайм-ауте можно увеличить время ожидания и уменьшить параллелизм:

```bash
UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=4 uv sync --locked
```

<a id="limitations"></a>
## Диагностика, остановка и ограничения

| Симптом | Что проверить |
|---|---|
| Producer/consumer не подключается к Kafka | `docker compose logs kafka`, адрес `localhost:19092` с хоста и `kafka:29092` из контейнера |
| В Postgres не растёт count | Готовность БД, логи consumer, соответствие topic, group и `DATABASE_URL` |
| Повтор Sparkov не увеличивает count | Это ожидаемая дедупликация по стабильному event_id |
| Sparkov CSV отсутствует или SHA не совпал | `python -m src.datasets.download`; для отдельной копии есть `--directory` |
| Обучение отказалось от split | Нужен больший временной период с обоими классами, без случайного перемешивания |
| API даёт 503 / `model_loaded: false` | Доступность MLflow, имя/стадию модели или bundle; после исправления перезапустить API |
| Ошибка `libgomp.so.1` | Пересобрать актуальный Dockerfile с `libgomp1` |
| ClickHouse не получает события | Consumer exceptions, Kafka offsets и точный список топиков в DDL |
| Пустые ClickHouse-окна | Запросы смотрят последние минуты; исторический Sparkov идёт в отдельный топик и в этот контур не включён |
| CUDA provider включён, ускорения нет | Фактическое назначение операторов и стоимость передачи CPU/GPU |

Остановить отдельный API с сохранением данных:

```bash
docker compose --profile dataset stop api-sparkov
```

Остановить Compose-проект с опциональными сервисами, сохранив тома:

```bash
docker compose --profile api --profile dataset --profile onnx \
  --profile analytics --profile triton --profile profiling down
docker stop fraud-mlflow
```

MLflow запущен отдельно от Compose; его состояние хранится в собственном томе.
Каталоги `data/` и `artifacts/` также сохраняются локально и исключены из Git.

Стенд одноузловой: Kafka replication factor 1, обычный ReplacingMergeTree,
локальные учётные данные. Он демонстрирует интеграции и семантику доставки,
но не отказоустойчивый кластер. Для развития остаются потоковый расчёт фич,
автоматический скоринг raw-потока, validation/walk-forward и настройка порога,
оценка на полном Sparkov final test, нагрузка с контролируемой интенсивностью
и сравнение CPU/GPU на одинаковых больших batch.

## Неделя 7: Feature Store (Feast) + LLM-агент (vLLM + Qdrant)

Feast хранит одну схему девяти фич для исторических выборок и online-выдачи.
`get_historical_features` выбирает снимок на момент события с point-in-time join.
Parity-тест сверяет Parquet и материализованный Redis на одном снимке.
Обучение проекта по-прежнему читает обычный SQL-датасет. Redis хранит последний
снимок по пользователю и читает поля пачкой через pipeline, что сокращает
сетевые обращения. Задержка зависит от окружения. [Online store Feast](https://docs.feast.dev/getting-started/components/online-store)

Qdrant хранит 12 учебных правил и 6 синтетических инцидентов в коллекции
`fraud_knowledge`. FastEmbed строит 384-мерные мультиязычные векторы локально.
Qdrant поддерживает HNSW, фильтрацию по payload и распределённое развёртывание.
vLLM обслуживает Qwen2.5-1.5B-Instruct-AWQ и поддерживает continuous batching
и PagedAttention. [FastEmbed](https://qdrant.github.io/fastembed/examples/Supported_Models/) · [vLLM в Docker](https://docs.vllm.ai/en/v0.11.1/deployment/docker/) · [Модель Qwen AWQ](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-AWQ)

### Архитектура LLM-подсистемы

```mermaid
flowchart TD
    Client["Клиент или аналитик"]
    Score["POST /score<br/>модель скоринга"]
    Explain["POST /explain<br/>признаки и risk_score"]
    Verdict["GET /llm/users/{user_id}/verdict"]
    Health["GET /llm/health"]
    Client <-->|"Скоринг операции"| Score
    Client -->|"Передаёт признаки и полученный score"| Explain
    Client -->|"Передаёт user_id"| Verdict
    Client --> Health

    Kafka["Kafka<br/>transactions и scored-transactions"]
    Kafka -->|"Kafka Engine и Materialized View"| CH["ClickHouse<br/>fraud.transactions"]
    Verdict -->|"Параметризованный SELECT FINAL"| CH
    CH -->|"Последняя операция, скоринг и окна 1 ч / 24 ч"| Verdict

    Explain --> Safe["Фильтр входных полей"]
    Verdict --> Safe
    Safe --> Match["Проверка условий учебных правил"]
    Match --> Context["Отбор правил и связанных инцидентов"]
    Match -->|"Только для вердикта<br/>правила и сохранённый скоринг"| Status["Статус проверки"]

    Files["rules.json и incidents.json"]
    Files -->|"Локальные условия и тексты"| Match
    Files --> Index["python -m src.llm.rag<br/>FastEmbed"]
    Index --> Qdrant["Qdrant<br/>fraud_knowledge"]
    Context <-->|"Поиск по вектору признаков"| Qdrant
    Context --> Prompt["Сборка промпта и ключа кэша"]
    Prompt --> Cache["Redis DB 1<br/>кэш объяснений"]
    Cache -->|"Промах"| VLLM["vLLM<br/>Qwen2.5-1.5B-Instruct-AWQ"]
    Cache -->|"Попадание"| Guard["Проверка текста"]
    VLLM --> Guard
    Guard -->|"Допустимый ответ"| Response["Объяснение и ID правил"]
    Guard -->|"Запись нового ответа"| Cache
    Guard -->|"Ответ отклонён"| Fallback["Объяснение по локальным правилам"]
    Cache -->|"Ошибка Redis"| Fallback
    VLLM -->|"Ошибка модели"| Fallback
    Fallback --> Response
    Response --> Client
    Status --> Client

    Health -.-> Cache
    Health -.-> Qdrant
    Health -.-> VLLM
```

**Входные API.** `POST /explain` получает признаки и готовый `risk_score`
от клиента. Клиент может взять оценку из `POST /score`. Для вердикта по
пользователю backend сам получает признаки активности и сохранённый скоринг
из ClickHouse. `FINAL` выбирает актуальные версии событий. Если результат
скоринга ещё не поступил, API передаёт этот факт в объяснение и учитывает
его при выборе статуса. [Маршруты LLM](src/api/llm_router.py) · [Запрос ClickHouse](src/llm/clickhouse.py)

**Контекст для модели.** Фильтр пропускает числовые признаки и значения из
справочников. Агент проверяет условия правил в Python, ищет по признакам в
Qdrant и подбирает учебные инциденты, связанные со сработавшими правилами.
В промпт входят признаки, оценка скоринга при наличии и найденный контекст.
`user_id` используется в запросе к ClickHouse и в промпт не передаётся.
[Агент](src/llm/agent.py) · [Фильтры](src/llm/guardrails.py) · [Индексация и поиск](src/llm/rag.py)

**Генерация и кэш.** vLLM вызывается через OpenAI-совместимый API.
Агент проверяет текст, в том числе ссылки на правила и наличие персональных
данных, и сохраняет допустимый результат в Redis на 3600 секунд. Ключ
учитывает промпт и настройки модели. Поиск контекста выполняется перед
чтением кэша. Если Qdrant недоступен, модель получает промпт без найденных
правил и инцидентов. При ошибке Redis или vLLM либо отклонении текста агент
возвращает шаблонное объяснение. В ответе поля `backend`, `cached` и
`guardrail_triggered` помогают различить эти случаи. [Клиент vLLM](src/llm/vllm_client.py) · [Агент](src/llm/agent.py)

**Связь с Feast.** Признаки рассчитываются из PostgreSQL и проходят через
`dataset.csv → Parquet → Feast → Redis (DB 0) → GET /features/{user_id}`.
Feast обновляет снимки при запуске материализации и выдаёт их в течение часа
с момента исходной операции. У часовых и суточных окон есть различие в
семантике. SQL-датасет Feast считает историю **до** операции и исключает
события с той же меткой времени. Вердикт в ClickHouse включает последнюю
операцию в окна. При переходе вердикта на Feast понадобится согласовать
окна и добавить скоринг в снимок. [SQL-расчёт](sql/features.sql) · [Конфигурация Feast](feast_repo/feature_store.yaml)

### Локальный запуск

Для extra `llm` используйте Python 3.11 или 3.12. Для vLLM нужны Docker
Compose и NVIDIA Container Toolkit. Сервис vLLM использует runtime `nvidia`
и передаёт ему `NVIDIA_VISIBLE_DEVICES=all`. Эта конфигурация работает с CDI
через NVIDIA Container Runtime. Если Docker сообщает
`unknown or invalid runtime name: nvidia`, проверьте список runtime через
`docker info --format '{{json .Runtimes}}'` и зарегистрируйте `nvidia`
для вашего Docker Engine. [Настройка NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuring-docker) · [Поддержка CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

Хостовые порты привязаны к loopback.
Если Triton уже слушает порт 8001, выполните `export VLLM_PORT=8004` до запуска
Compose и API.

При первом запуске vLLM скачивает веса в том `huggingface_cache` и
инициализирует модель. Для этого healthcheck даёт 15 минут до учёта
неудачных проверок. Если `up --wait` вернул `unhealthy`, а контейнер
продолжает скачивать веса, следите за запуском через
`docker compose --profile llm logs -f vllm`. Контейнер может перейти в
`healthy` после успешной проверки `/health`.

По умолчанию Compose загружает `vllm/vllm-openai:v0.11.1` из Docker Hub.
Для образа NVIDIA NGC задайте `VLLM_IMAGE=nvcr.io/nvidia/vllm:26.01-py3`.
Если NGC возвращает `403 Forbidden`, проверьте доступ к образу и при
необходимости войдите через `docker login nvcr.io --username '$oauthtoken'`,
указав ключ NGC в качестве пароля. [Документация NVIDIA NGC](https://docs.nvidia.com/ngc/latest/ngc-user-guide.html)

```bash
uv sync --locked --extra llm
docker compose --profile llm up -d --wait redis qdrant vllm

# Сначала подготовьте актуальный data/dataset.csv обычным SQL-пайплайном.
uv run --locked --extra llm python scripts/export_feast.py
uv run --locked --extra llm feast -c feast_repo apply
uv run --locked --extra llm python scripts/feast_materialize.py

# Первая индексация скачивает модель эмбеддингов. Повтор обновляет те же ID.
uv run --locked --extra llm python -m src.llm.rag
uv run --locked --extra llm uvicorn src.api.main:app --port 8000
```

`scripts/feast_materialize.py` также применяет определения Feast, поэтому
ручной вызов `feast apply` можно опустить. Для одного Feast достаточно
`docker compose --profile llm up -d --wait redis`. Хост, порты и модели LLM
можно переопределить через `QDRANT_URL`, `VLLM_BASE_URL`, `VLLM_MODEL` и
`LLM_REDIS_URL`; Feast использует `feast_repo/feature_store.yaml`.

```bash
curl -fsS http://localhost:8000/features/health
curl -fsS http://localhost:8000/features/user_42
curl -fsS http://localhost:8000/llm/health
curl -fsS http://localhost:8000/explain \
  -H 'Content-Type: application/json' \
  -d '{"transaction":{"amount":65000,"currency":"RUB","hour_of_day":3,"is_new_merchant":1},"risk_score":0.86}'
```

- TTL FeatureView составляет 1 час. API проверяет время исходного события и
  возвращает пустые фичи для отсутствующих, просроченных и недоступных снимков.
  Для примера `user_42` нужен снимок этого пользователя за последний час.
  Поля `amount` и `is_new_merchant` относятся к операции, по которой сделан снимок.
  Материализация запускается вручную, в production её можно планировать в Airflow.
- `/explain` описывает уже рассчитанную оценку риска. Решение о фроде находится
  вне LLM. Денежные пороги учебных правил заданы в RUB, валюта по умолчанию RUB.
  Идентификаторы, свободный текст и контактные поля заменяются маркером
  `[REDACTED]` до retrieval, запроса к модели и вычисления ключа кэша.
- Если Qdrant недоступен, vLLM получает только обезличенные данные транзакции
  и score. При ошибке Redis, vLLM или отклонении текста фильтром ответ строится
  по локальным правилам. Успешные объяснения кэшируются на 3600 секунд.

### Вердикт по пользователю из ClickHouse

```bash
docker compose --profile analytics up -d --wait clickhouse
curl -fsS http://localhost:8000/llm/users/user_42/verdict
```

Для запроса нужны транзакции этого пользователя в `fraud.transactions` и
запущенный API. Подключение настраивается через `CLICKHOUSE_URL`,
`CLICKHOUSE_USER` и `CLICKHOUSE_PASSWORD`.

API читает актуальные версии событий, берёт последнюю операцию и считает
активность за час и сутки до неё включительно. Денежные суммы для правил
считаются по операциям в RUB. Применяются правила, для которых есть признаки.
vLLM объясняет результат по этим признакам и связанным учебным инцидентам
из Qdrant. Идентификатор пользователя в промпт не передаётся.

- `review_required` — сработало учебное правило или скоринг пометил последнюю
  операцию для проверки.
- `no_signal` — доступные правила и скоринг не дали сигналов.
- `insufficient_data` — правила не сработали, а сохранённый результат
  скоринга неполон.

Код `404` означает, что транзакций нет, а `503` — что ClickHouse не вернул
доступные данные.

#### Варианты ускорения чтения вердикта

| Вариант | Путь чтения | Когда имеет смысл |
|---|---|---|
| ClickHouse | API читает операции и скоринг при каждом вызове | Текущая реализация держит историю и скоринг в одном источнике |
| Redis-кэш снимка | API ищет снимок по `user_id`, а при промахе или истечении TTL читает ClickHouse и обновляет кэш | Часто повторяются запросы к одному пользователю и допустима задержка обновления в пределах TTL |
| Feast поверх Redis | Поток транзакций и скоринга обновляет снимок, API читает его через Feast | Один набор признаков нужен нескольким потребителям и для исторических выборок |

Для Redis-кэша снимка понадобятся время последней операции, признаки окон,
`risk_score` и `is_fraud_predicted`. Поздний результат скоринга должен
обновлять снимок или инвалидировать ключ. Это отдельный ключ с собственным
TTL, поскольку кэш объяснений хранит уже сгенерированный текст.

Для варианта с Feast понадобится источник, который публикует снимки по
`user_id` по мере поступления транзакций и результатов скоринга. В схему
снимка нужно добавить скоринг и время последней операции, а при обновлении
учитывать версии событий, чтобы поздняя устаревшая запись не перезаписывала
актуальную. ClickHouse сохраняет историю и может служить резервным источником
при отсутствии свежего снимка. Оба варианта ускорения описывают возможные
изменения архитектуры.

```bash
uv run --locked --extra llm --extra inference pytest
uv run --locked --extra llm --extra inference mypy --strict \
  src/ feast_repo/ scripts/export_feast.py scripts/feast_materialize.py \
  tests/test_llm.py tests/test_feast.py
```
