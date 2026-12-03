# fraud-platform

Платформа антифрода для портфолио в банковском антифроде.
Генерация синтетических транзакций, Kafka, строгая валидация Pydantic v2,
Postgres, LightGBM + MLflow Registry, API скоринга с ONNX и потоковая аналитика ClickHouse.
`is_fraud` — синтетическая метка по эвристике; `is_fraud_predicted` — решение модели.

Генератор поддерживает `--source synthetic` (по умолчанию) и `--source sparkov`
для replay публичного датасета. Сквозной запуск описан в разделе
[«Публичный датасет: недели 1–4»](#публичный-датасет-недели-14).

## Требования

- Python 3.11+.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) для управления Python-окружением
  и зависимостями.
- Docker с Docker Compose v2.
- Свободные порты 19092 и 5432.

Kafka запускается в KRaft-режиме из официального образа `apache/kafka:3.7.2`.
Он заменяет недоступный тег `bitnami/kafka:3.7`; настройки Compose адаптированы
под Apache Kafka. Описание образа: [документация Apache](https://kafka.apache.org/37/getting-started/docker/).

Kafka доступна с хоста по `localhost:19092`: внешний порт 19092 направляется
на порт 9092 контейнера. В `.env` используется `KAFKA_BOOTSTRAP_SERVERS=localhost:19092`.

## Первый запуск

Из корня проекта установите зависимости и запустите инфраструктуру:

```bash
cp .env.example .env
uv sync --locked
docker compose up -d
```

`uv sync --locked` создаёт `.venv` и устанавливает проект и группу `dev` по `uv.lock`.
Активировать окружение вручную не требуется: команды выполняются через `uv run`.
В `.python-version` выбран Python 3.12, как в существующей `.venv`;
если его нет, uv может загрузить интерпретатор.
Можно использовать другой установленный Python 3.11+: `uv sync --locked --python 3.11`.
Если `.env` уже существует, сохраните его настройки и пропустите копирование.

Дождитесь готовности Kafka и Postgres; состояние и логи доступны через
`docker compose ps` и `docker compose logs kafka postgres`.
Таблица и индексы создаются через `sql/init.sql` при первой инициализации тома Postgres.
Топик `transactions` Kafka создаёт автоматически при первом обращении.

Терминал 1:

```bash
uv run --locked python -m src.producer.generator
```

Терминал 2 (из того же каталога):

```bash
uv run --locked python -m src.consumer.main
```

Остановка процессов: `Ctrl+C`. Остановка инфраструктуры с сохранением данных:
`docker compose down`.

## Проверка данных

```bash
docker compose exec postgres psql -U fraud -d fraud_db -c "SELECT count(*), sum(case when is_fraud then 1 else 0 end)::float/NULLIF(count(*), 0) as fraud_rate FROM transactions;"
```

После очистки таблицы (`TRUNCATE transactions;`) и прогона продюсера 3–5 минут
в таблице должно быть 1000–3000 строк, `fraud_rate` — 0.08–0.12, `bad_merchant > 0`.
Фактический прогон с `FORCE_HOUR=3`: 2258 строк, 230 фрод-строк, fraud_rate 0.1019,
bad_merchant 108. Если fraud_rate выше 0.12 — проверьте, что таблица была очищена
перед прогоном, иначе данные смешиваются со старыми. Если ниже 0.08 — проверьте,
что `FORCE_HOUR=3` установлен (иначе ночное правило не срабатывает).

Эквивалент через имя или ID контейнера (`<postgres>` замените значением из
`docker compose ps -q postgres`):

```bash
docker exec -it <postgres> psql -U fraud -d fraud_db -c "SELECT count(*), sum(case when is_fraud then 1 else 0 end)::float/NULLIF(count(*), 0) as fraud_rate FROM transactions;"
```

## Проверка кода

```bash
uv run --locked pytest
uv run --locked mypy --strict src/
uv run --locked ruff check src/
```

## Управление зависимостями

Основные зависимости описаны в `[project.dependencies]`, инструменты разработки —
в `[dependency-groups].dev`. Группа `dev` подключается uv по умолчанию.
`pyproject.toml`, `uv.lock` и `.python-version` хранятся в Git; `.venv` игнорируется.
Отдельный пакет `types-faker` не используется: он отсутствует в PyPI.

В `pyproject.toml` настроено зеркало PyPI TUNA Университета Цинхуа:
`https://pypi.tuna.tsinghua.edu.cn/simple`. `uv.lock` также использует это зеркало,
поэтому обычная команда `uv sync --locked` скачивает пакеты с него.
Настройка действует только для этого проекта.
Описание зеркала: [документация TUNA](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/).

```bash
uv add <package>
uv add --dev <package>
uv lock --upgrade-package <package>
uv sync --locked
```

Для установки только основных зависимостей используйте `uv sync --locked --no-dev`.
Для запуска без группы разработки также добавляйте `--no-dev` к `uv run`.
Подробнее: [управление зависимостями uv](https://docs.astral.sh/uv/concepts/projects/dependencies/).

## Тайм-аут при установке зависимостей

Если `uv sync --locked` завершается с `operation timed out` при скачивании
из зеркала, повторите установку с большим временем ожидания,
числом повторных попыток и меньшим количеством параллельных загрузок:

```bash
UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=4 uv sync --locked
```

Это параметры текущей команды; добавлять их в `.env` приложения не требуется.
Если тайм-аут повторяется, проверьте доступность `pypi.tuna.tsinghua.edu.cn`
через другое подключение или настройки используемого VPN/прокси.
Описание параметров: [переменные окружения uv](https://docs.astral.sh/uv/configuration/environment/).

## Архитектура (неделя 1)

```text
Producer --> Kafka[transactions] --> Consumer --> Postgres
```

Producer генерирует события с UUID, временем UTC и суммой от 10 до 50 000 RUB.
С вероятностью 1% merchant_id — `merchant_casino_*`, ещё с 1% — `merchant_crypto_*`,
иначе — `merchant_????_###`. Метка `is_fraud` срабатывает по трём правилам:
merchant casino/crypto (2%), `amount > 30000` с вероятностью 0.15 (~6%), ночное
время (2–5 UTC) + `amount > 30000` с вероятностью 0.1 (~0.7%). Переменная окружения
`FORCE_HOUR` позволяет зафиксировать час для воспроизводимого тестирования ночного
правила (например, `FORCE_HOUR=3`). Ожидаемый fraud_rate — 0.08–0.12; на практике
0.1019 на 2258 строках. Для обучения модели используется `scale_pos_weight` и PR-AUC,
а не accuracy.

Consumer проверяет сообщения и пропускает невалидные JSON и транзакции с записью
предупреждения в лог. UUID и дата принимаются в строковом формате JSON; остальные
поля валидируются строго, неизвестные поля запрещены.
После commit в Postgres consumer подтверждает Kafka offset: доставка at-least-once.
`ON CONFLICT (event_id) DO NOTHING` делает повторную обработку события идемпотентной.
При ошибке БД consumer завершится без подтверждения текущего сообщения;
после перезапуска оно будет прочитано повторно.

Конфигурация загружается из `.env`; список переменных приведён в `.env.example`.
Для адресов по умолчанию producer и consumer запускаются на хосте.

## Неделя 2: rolling-фичи и датасет

Скрипт `src/features/build_dataset.py` считает rolling-фичи по истории транзакций
пользователя и сохраняет датасет в `data/dataset.csv` для обучения модели на неделе 3.

### Запуск

```bash
uv run --locked python -m src.features.build_dataset
```

Ожидание: 300–1800 строк (зависит от времени работы продюсера), `fraud_rate` 0.02–0.06,
0 NaN в фичах. Фактический прогон: 541 строка, fraud_rate 0.0425, 0 NaN.
Датасет сохраняется в `data/dataset.csv` (директория `data/` в `.gitignore`).

### Колонки датасета

| Колонка | Описание |
|---|---|
| `event_id`, `user_id`, `merchant_id`, `amount`, `timestamp`, `is_fraud` | Исходные поля транзакции |
| `tx_count_1h` | Число транзакций пользователя за час до текущей (не включая текущую) |
| `tx_sum_1h` | Сумма `amount` за час до текущей |
| `tx_sum_24h` | Сумма `amount` за 24 часа до текущей |
| `tx_count_24h` | Число транзакций за 24 часа до текущей |
| `avg_amount_7d` | Средний `amount` за 7 дней до текущей |
| `is_new_merchant` | 1, если `merchant_id` не встречался у пользователя до текущей транзакции |
| `hour_of_day`, `day_of_week` | Час (0–23) и день недели (0–6, 0 = воскресенье) в UTC |

### Почему `RANGE`, а не `ROWS`

`RANGE BETWEEN INTERVAL '1 hour' PRECEDING` учитывает реальное время: окно покрывает
все транзакции за последний час, даже если их 2 или 200. `ROWS BETWEEN 10 PRECEDING` —
это «10 строк назад», что для неравномерного потока транзакций не имеет физического
смысла. Для антифрода нужно именно временное окно.

### Защита от leakage

Все агрегаты считаются **только по строкам до текущей**: `EXCLUDE GROUP` в окне
исключает текущую транзакцию (и любые другие с тем же `timestamp`);
`is_new_merchant` через `NOT EXISTS` по `timestamp < tx.timestamp` — проверяются
только строго прошлые транзакции. Без этого модель на обучении увидела бы сумму,
в которую уже входит `amount` текущей транзакции, и выучила бы
«если `tx_sum_1h ≈ amount`, то это первая транзакция за час» — это утечка, а не сигнал.

### Проверка фичей

```bash
python -c "
import csv
with open('data/dataset.csv') as f:
    rows = list(csv.DictReader(f))
active = [r for r in rows if int(r['tx_count_1h']) > 0]
print(f'Строк с tx_count_1h > 0: {len(active)} из {len(rows)}')
"
```

Ожидание: ~20–30% строк имеют `tx_count_1h > 0` (у пользователя была история за час).
Фактический прогон: 119 из 541 (22%). Для первых транзакций пользователя
`tx_count_1h = 0`, `tx_sum_1h = 0`, `avg_amount_7d = 0`, `is_new_merchant = 1` —
это корректно.

## Неделя 3: LightGBM + MLflow + FastAPI

### Запуск MLflow

    docker run -d --name fraud-mlflow -p 5000:5000 -v fraud-platform_mlflow_data:/mlflow ghcr.io/mlflow/mlflow:v2.16.2 mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:////mlflow/mlflow.db --serve-artifacts --default-artifact-root mlflow-artifacts:/ --artifacts-destination /mlflow/artifacts

UI: http://localhost:5000. Проверка: `curl http://localhost:5000/health` → OK.

### Обучение

    uv run --locked python -m src.ml.train

В логах выводятся размеры train/test, их временные границы, fraud_rate и метрики.
Модель регистрируется в MLflow как `fraud-lightgbm`.

### Временной train/test split

Датасет обязательно содержит `timestamp` с часовым поясом. Загрузчик переводит
время в UTC; перед обучением строки сортируются по timestamp независимо от порядка
в CSV. Первые примерно 80% — train, последние 20% — test. Если граница попадает
в группу одинаковых timestamps, вся группа переносится в test. Инвариант:
`max(train.timestamp) < min(test.timestamp)`; фактическая доля test может быть
больше 20%. `timestamp` используется только для разделения и не входит в фичи.

Перемешивания и стратификации нет. Если в train или test остался один класс,
обучение завершается с понятной ошибкой до регистрации: нужно расширить период
данных, а не перемешать будущее с прошлым. `scale_pos_weight` считается только
по train. MLflow сохраняет `split_strategy=chronological`, размеры выборок,
запрошенную/фактическую долю test и временные границы обеих выборок.

Такой holdout проверяет прогноз для будущих транзакций. Один пользователь может
встречаться в обеих выборках: прошлую историю существующего пользователя допустимо
использовать, будущую — нет. Качество на полностью новых пользователях потребует
отдельного группового теста. Почему случайное разбиение ненадёжно для временных
данных: [scikit-learn — Time Series Split](https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split).

SQL-фичи test используют только события, произошедшие строго раньше каждого
тестового события, включая уже наблюдавшуюся часть test-периода; метки других
событий в rolling-фичи не входят. Это соответствует последовательному online
скорингу, где история обновляется после каждой транзакции. При появлении задержки
меток/пересекающихся target-окон понадобится также временной gap. Для подбора
параметров и порога нужен отдельный более ранний validation-период или walk-forward;
финальный test нельзя использовать для выбора модели и порога.

Проверочный локальный прогон 2026-12-03 на текущем CSV (2258 строк) с теми же
параметрами LightGBM: train 1806, test 452. Граница в UTC:
train заканчивается `2026-12-02T21:01:33.504045Z`, test начинается
`2026-12-02T21:01:33.635953Z`; fraud_rate — 0.0980 и 0.1173 соответственно.

| Временной holdout | Значение |
|---|---|
| PR-AUC (average precision) | 0.2929 |
| ROC-AUC | 0.8015 |
| recall@FPR≤1% | 0.0 |

Прогон выполнен в изолированном временном MLflow, без замены модели API.
Случайный split не обязан завышать каждую метрику: здесь PR-AUC вырос, но
ROC-AUC и recall при низком FPR снизились. Период датасета занимает лишь несколько
минут; для проверки устойчивости во времени нужны более длинная история
и несколько последовательных validation-окон.

### Перевод модели в Staging

    uv run --locked python scripts/promote_model.py

Скрипт переводит версию 5 в Staging через `MlflowClient.transition_model_version_stage`. CLI `mlflow models transition-version` в MLflow 2.15+ удалён, поэтому используется Python API.

### Запуск API

    uv run --locked uvicorn src.api.main:app --reload --port 8000

Проверка:

    curl http://localhost:8000/health
    # → {"status":"ok","model_loaded":true}

    curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{"amount": 49000, "tx_count_1h": 0, "tx_sum_1h": 0, "tx_sum_24h": 0, "tx_count_24h": 0, "avg_amount_7d": 0, "is_new_merchant": 1, "hour_of_day": 3, "day_of_week": 2}'
    # → {"risk_score":0.768,"is_fraud_predicted":true,"model_version":"5"}

### Метрики и ограничения синтетики

Исторические версии модели (MLflow Registry), оценённые **старым случайным
разбиением**. Эти значения не подтверждают качество на будущем временном периоде;
после исправления сплита метрики нужно пересчитать. Существующие версии в Registry
не изменяются задним числом.

| Версия | Строк | fraud_rate | PR-AUC | ROC-AUC | recall@FPR≤1% | Что изменилось |
|---|---|---|---|---|---|---|
| 1 | 541 | 0.0425 | 0.2365 | 0.8846 | 0.0 | Маленькая выборка, переобучение |
| 2 | 5174 | 0.0417 | 0.0715 | 0.5946 | 0.0465 | Больше данных, сигнал «размылся» |
| 3 | 2750 | 0.0313 | 0.0617 | 0.6170 | 0.0 | random 0.3, ночь не срабатывала |
| 4 | 5042 | 0.0329 | 0.0538 | 0.5892 | 0.0 | random 0.1, ночь не срабатывала |
| **5** | **2258** | **0.1019** | **0.2561** | **0.8127** | **0.022** | **FORCE_HOUR=3 + amount > 30000 × 0.15** |

Версия 5 используется в текущем демо API. Исторический выбор и сравнение версий
опирались на случайный holdout; для выбора следующей версии нужны временные
validation/test-периоды. Результаты версий с разными датасетами напрямую не сопоставимы.

Историческое распределение скоров на случайном тесте (версия 5):

| Группа | Средний скор | 90-й / 99-й перцентиль |
|---|---|---|
| Фрод | 0.733 | 90-й: 0.865 |
| Не-фрод | 0.233 | 99-й: 0.841 |

Это описание старого эксперимента, а не оценка временной обобщающей способности.
Порог 0.5 — фиксированный порог демо. Оптимальность порога из средних скоров
не следует: его нужно выбирать на validation по допустимому FPR/стоимости ошибок,
затем один раз оценивать на финальном временном test.

Примеры запросов:

| Пример | risk_score | is_fraud_predicted | Интерпретация |
|---|---|---|---|
| Ночь + крупная сумма + нет истории (`tx_count_1h=0`) | 0.768 | true | Классический фрод по правилам |
| Ночь + крупная сумма + активная история (`tx_count_1h=3`) | 0.273 | false | Активная история гасит подозрительность |
| День + маленькая сумма + история (`amount=1000, tx_count_1h=2`) | < 0.3 | false | Нормальная транзакция |

`FORCE_HOUR=3` позволяет воспроизводимо тестировать ночное правило. fraud_rate
около 10% в синтетике помогает исследовать сигнал, но не воспроизводит банковский
поток. Качество оценивается по PR-AUC, ROC-AUC и recall при ограничении FPR.
`recall_at_fpr_1pct` — описательная точка тестовой кривой, а не порог для API;
порог, найденный на test, нельзя переносить в API как результат настройки.

## Неделя 4: Docker + compose + тесты API

### Сборка и запуск API

    docker compose --profile api up -d --build

API собирается из multi-stage Dockerfile и публикует порт 8000. MLflow должен
быть запущен на хосте, а версия модели — находиться в `Staging`.

Если контейнер `fraud-mlflow` уже создан, перед запуском API запустите его
и дождитесь ответа `OK`:

```bash
docker start fraud-mlflow
curl --fail http://localhost:5000/health
```

API загружает модель только при старте. Если MLflow был недоступен в этот момент,
`/health` вернёт `model_loaded: false`, а `/score` — 503 даже после запуска MLflow.
После восстановления MLflow перезапустите API:

```bash
docker compose restart api
docker compose logs --tail=50 api
```

В логах должна появиться строка `Загружена модель fraud-lightgbm`. Docker-статус
`healthy` проверяет только доступность `/health`, поэтому сам по себе не означает,
что модель загружена.

Проверка:

    curl http://localhost:8000/health
    # → {"status":"ok","model_loaded":true}

    curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{"amount": 49000, "tx_count_1h": 0, "tx_sum_1h": 0, "tx_sum_24h": 0, "tx_count_24h": 0, "avg_amount_7d": 0, "is_new_merchant": 1, "hour_of_day": 3, "day_of_week": 2}'
    # → {"risk_score":0.768,"is_fraud_predicted":true,"model_version":"5"}

### Docker-тесты API

Обычный `pytest` исключает тесты с маркером `docker`. Запускайте их отдельно,
когда API-контейнер и MLflow доступны:

    uv run --locked pytest -m docker

Тесты проверяют загрузку модели, риск для явного фрода и нормальной транзакции.
Если API недоступен, тесты пропускаются с сообщением `API not running`.

### Остановка

    docker compose --profile api down

### Решения Docker

- `host.docker.internal` указывает из API-контейнера на хост, где работает MLflow;
  для этого в Compose задан `extra_hosts`.
- Multi-stage сборка устанавливает зависимости в builder, а runtime получает только
  `.venv` и код, что уменьшает итоговый образ.
- Runtime запускает процесс от пользователя `app` (UID 1000), а не от root.
- В runtime установлен `libgomp1` — библиотека OpenMP, необходимая LightGBM.
  Импорт LightGBM проверяется при сборке итогового образа. Без этой библиотеки
  загрузка модели завершается ошибкой `libgomp.so.1: cannot open shared object file`,
  `/health` возвращает `model_loaded: false`, а `/score` — 503.
- Профиль `api` оставляет API опциональным: обычный `docker compose up` по-прежнему
  поднимает только Kafka и Postgres.

## Неделя 5: ClickHouse — нативная интеграция с Kafka

### Почему ClickHouse, а не Postgres

Postgres остаётся операционным хранилищем: уникальность `event_id`, транзакции,
точечные обращения и история для rolling-фичей. ClickHouse получает независимую
копию потока для частых аналитических сканирований: группировок по merchant,
перцентилей риска и количества событий по минутам. Это разделяет нагрузку
скоринга и аналитики; миграция операционной БД не требуется.

| Задача | Postgres | ClickHouse в этом проекте |
|---|---|---|
| Запись и повторная доставка | PK + `ON CONFLICT` | Пакетная запись из Kafka + `ReplacingMergeTree` |
| Чтение | Точечные запросы и история пользователя | Колоночное чтение полей для агрегатов |
| Дедупликация | Сразу при вставке | Фоновые merge; для точного результата — `FINAL` |
| Получение Kafka-событий | Python consumer | Kafka engine + Materialized View внутри ClickHouse |
| Роль | Операционные данные | Аналитическая копия потока |

На текущем учебном объёме Postgres справился бы и с этими запросами. Выбор
ClickHouse демонстрирует отдельный OLAP-контур для роста аналитической нагрузки;
сравнительный нагрузочный benchmark пока не проводился.

### Поток и контракт событий

```mermaid
flowchart LR
    P[Producer] --> K[Kafka: transactions]
    K --> C[Python consumer] --> PG[(Postgres)]
    D[Демо: реальный /score] --> S[Kafka: scored-transactions]
    D --> K
    K --> E[ClickHouse: Kafka engine]
    S --> E
    E --> MV[Materialized View]
    MV --> T[(ReplacingMergeTree)]
    T --> Q[SQL с FINAL]
```

DDL: [`sql/clickhouse/001_init.sql`](sql/clickhouse/001_init.sql).
`fraud.transactions_kafka` читает JSONEachRow из обоих топиков через внутренний
адрес `kafka:29092`; MV автоматически сохраняет строки в `fraud.transactions`.
Отдельная группа `clickhouse-fraud-v1` не влияет на offsets Postgres consumer.
Настройки транспорта: [`config/clickhouse/kafka.xml`](config/clickhouse/kafka.xml).
Механизм описан в [документации Kafka engine](https://clickhouse.com/docs/engines/table-engines/integrations/kafka).

Исходный `Transaction` не содержит оценку модели: `risk_score`, `is_fraud_predicted`
и `model_version` в ClickHouse остаются `NULL`, `event_version = 0`.
[`ScoredTransaction`](src/models/scored_transaction.py) сохраняет тот же `event_id`
и добавляет результат `/score` с `event_version >= 1`. Топик с оценками отделён
от исходного, чтобы строгая схема Postgres consumer продолжала работать.
`is_fraud` и решение модели хранятся раздельно; top merchant считает решения модели.

### Запуск

Свободные локальные порты: 8123 (HTTP / SQL Play) и 9000 (native protocol).
ClickHouse закреплён на версии `25.8.33.6`; данные сохраняются в `clickhouse_data`.

```bash
docker compose --profile analytics up -d --wait clickhouse
docker compose --profile analytics ps
curl --fail -u fraud:fraud http://localhost:8123/ping
```

Сервис `kafka-init` сначала создаёт оба топика с `--if-not-exists`, затем запускается
ClickHouse. Существующий топик и его сообщения сохраняются. Новые топики имеют
3 partition и replication factor 1; число partition существующего топика не меняется.
При отсутствии сохранённых offsets новая группа читает с `earliest` в пределах
Kafka retention. Обычный producer уже автоматически заполняет ClickHouse:

```bash
uv run --locked python -m src.producer.generator
```

Для аналитики реальных оценок сначала запустите MLflow и API по инструкциям выше
и убедитесь, что `/health` возвращает `model_loaded: true`, затем:

```bash
uv run --locked python -m src.producer.scored_demo --count 120
```

Демо создаёт 120 синтетических транзакций, получает оценки из `/score`, публикует
исходные события и их оценённые версии. Каждую десятую оценку отправляет повторно:
итого 252 Kafka-сообщения должны дать 120 уникальных событий в ClickHouse.
Наличие других producer и старых сообщений увеличит общий размер таблицы.

У каждого демо-пользователя нет истории: rolling-агрегаты нулевые. Время события
сдвинуто на 0–11 минут назад для заполнения аналитического окна, час и день недели
в запросе скоринга соответствуют этому времени в UTC. Это ограниченный генератор
для проверки интеграции; обычный producer не получает ML-оценки автоматически.
Потоковый расчёт rolling-фичей и промышленный скорер — отдельный следующий этап.
При ошибке API демо завершается с ошибкой, оценки не подменяются случайными числами.

### At-least-once и дедупликация

Запись блока и commit Kafka offset не образуют общую транзакцию: при сбое между
ними возможен повтор. `ReplacingMergeTree(event_version) ORDER BY event_id`
оставляет максимальную версию для каждого `event_id`; более поздний повтор raw
не заменит уже оценённую версию. Повтор одной версии должен содержать те же
бизнес-поля; при перескоринге издатель обязан увеличить `event_version`.

Фоновые merge выполняются асинхронно. Все три запроса используют `FINAL`, поэтому
не завышают агрегаты из-за повторной доставки до merge. Детали:
[ReplacingMergeTree и FINAL](https://clickhouse.com/docs/engines/table-engines/mergetree-family/replacingmergetree).
`OPTIMIZE FINAL` для корректности запросов не требуется. Таблица намеренно без
разбиения по времени: дедупликация по `event_id` сохраняется даже при исправлении
timestamp. Цена решения — слабое отсечение по времени при больших объёмах;
для роста понадобится отдельно спроектировать неизменяемые ключи, партиции
и аналитические витрины. Простая суммирующая MV поверх повторов завысит счётчики.

### Три аналитических запроса

Окна считаются по времени события в UTC; будущие события исключены.
Исходные события без оценок входят в count/min, но не в p99 и фрод-срабатывания.

| SQL | Результат |
|---|---|
| [`top_merchants.sql`](sql/clickhouse/top_merchants.sql) | Top-10 merchant по `is_fraud_predicted` за 15 минут |
| [`risk_quantile.sql`](sql/clickhouse/risk_quantile.sql) | `quantile(0.99)(risk_score)` за час; `OrNull` возвращает NULL при отсутствии оценок |
| [`count_per_minute.sql`](sql/clickhouse/count_per_minute.sql) | Число событий, оценок и срабатываний по минутам; пустые минуты заполнены нулями |

```bash
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud < sql/clickhouse/top_merchants.sql
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud < sql/clickhouse/risk_quantile.sql
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud < sql/clickhouse/count_per_minute.sql
```

`quantile` — приближённая оценка перцентиля. Встроенный SQL Play:
http://localhost:8123/play (user/password: `fraud` / `fraud`, локальный стенд).

Подключение и топик с оценками настраиваются переменными из `.env.example`;
имена топиков в DDL
должны соответствовать producer. Изменение SQL-файла не меняет уже созданные
таблицы: для существующего тома нужны явные `ALTER`/миграции. DDL с `IF NOT EXISTS`
можно безопасно повторить для создания отсутствующих объектов.

### Проверки и диагностика

```bash
uv run --locked pytest
uv run --locked pytest -m docker
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud --query "SELECT database, table, exceptions.text FROM system.kafka_consumers FORMAT Vertical"
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud --query "SELECT count(), uniqExact(event_id) FROM fraud.transactions FINAL"
```

Интеграционные тесты публикуют сообщения в Kafka и ждут их в ClickHouse: проверяют
дедупликацию, приоритет версии при обратном порядке доставки, точность Decimal,
UTC timestamp, NULL у raw-события, агрегаты и повреждённый JSON. Тестовые события
помечены merchant `integration_*`; они остаются в учебном потоке.

Ошибки разбора направляются в `system.dead_letter_queue` с исходным сообщением,
ошибкой и Kafka offset; обработка следующих сообщений продолжается. Это журнал
разбора, а не замена всей бизнес-валидации Pydantic. Таблица создаётся лениво
при первой ошибке; автоматического повторного проигрывания нет.
[Документация dead letter queue](https://clickhouse.com/docs/operations/system-tables/dead_letter_queue).

```bash
docker compose exec -T clickhouse clickhouse-client --user fraud --password fraud --query "SELECT event_time, kafka_topic_name, kafka_offset, error FROM system.dead_letter_queue ORDER BY event_time DESC LIMIT 10 FORMAT Vertical"
```

Не выполняйте аналитические `SELECT` из `fraud.transactions_kafka`: это транспорт.
Для replay нужна отдельная consumer group либо контролируемый reset её offsets
при остановленном потреблении; перезапуск ClickHouse сам по себе offsets не сбрасывает.
Стенд одноузловой: Kafka replication factor 1 и обычный ReplacingMergeTree
демонстрируют интеграцию и семантику доставки, но не отказоустойчивый кластер.

Остановка аналитики с сохранением данных: `docker compose --profile analytics stop clickhouse`.

## Неделя 6: ONNX, Triton и бенчмарки инференса

Экспортируется существующий LightGBM; CatBoost в проекте не используется.
Сравниваются одна и та же неизменяемая версия модели, порядок девяти фич и
порог. Переобучение/смена модели не смешиваются с оптимизацией инференса.

### Экспорт и проверка эквивалентности

```bash
uv sync --locked --extra inference --group benchmark
uv run --locked --extra inference --group benchmark python -m src.ml.export_onnx --version 5
```

Нужны работающий MLflow и CSV `data/dataset.csv`. Для новой модели укажите её
номер версии в Registry. Экспорт v5 проверяет производительность старой модели,
а не заменяет оценку качества временным holdout из недели 3.

Результат в игнорируемом Git каталоге `artifacts/inference/`:

- `lightgbm.txt` — тот же Booster для классического baseline;
- `model.onnx` — вход `features: float32[N,9]`, выход `probabilities: float32[N,2]`;
- `manifest.json` — версия, фичи, классы `[0,1]`, версии пакетов, SHA-256 и parity;
- `inputs.json` — до 256 равномерно выбранных строк CSV для нагрузки;
- `model_repository/fraud_lightgbm/<version>/model.onnx` и `config.pbtxt` — для Triton.

Конвертер вызывается с `zipmap=False`: вероятности возвращаются плотным тензором,
без словарей на каждую строку. Перед сохранением manifest проверяются ONNX graph,
вероятности на всём CSV и формы batch 1/32/256 (`rtol=1e-5`, `atol=1e-6`).
Также проверяется совпадение решений при пороге 0.5. Несовпадение останавливает
экспорт. При загрузке API проверяет контрольные суммы и контракт фич/классов.
[Конвертер ONNXMLTools](https://github.com/onnx/onnxmltools).

Для v5 на 2258 строках: максимальная абсолютная ошибка **2.79×10⁻⁷**,
изменений решения при пороге 0.5 — **0**. Это численная эквивалентность на
проверенной выборке; она не заменяет проверку на новых данных при следующем экспорте.

### Запуск API с разными backend

Исходный `/score` сохраняет контракт. Новый `/score/batch` принимает
`{"transactions": [<поля /score>, ...]}` и возвращает `{"predictions": [...]}`
в том же порядке. Допустимо 1–256 транзакций; весь batch выполняется одним вызовом
модели. `/metadata` показывает backend, версию, порядок фич и максимальный batch.

Локально, на отдельном порту:

```bash
INFERENCE_BACKEND=onnx MODEL_ARTIFACT_DIR=artifacts/inference INFERENCE_THREADS=1 \
  uv run --locked --extra inference uvicorn src.api.main:app --host 127.0.0.1 --port 8010
```

Для baseline замените `INFERENCE_BACKEND=onnx` на `lightgbm`, сохранив тот же
`MODEL_ARTIFACT_DIR`. Без этого каталога стандартный LightGBM API по-прежнему
загружает модель из MLflow. Выбор ONNX/Triton при ошибке не подменяется LightGBM:
API возвращает `model_loaded: false` и 503, чтобы результат замера не вводил в заблуждение.

Docker-вариант ONNX (после экспорта):

```bash
docker compose --profile onnx up -d --build api-onnx
curl http://localhost:8010/health
curl http://localhost:8010/metadata
```

Ожидаются `model_loaded: true`, `backend: onnx` и экспортированная версия модели.

### Triton

Профиль рассчитан на Linux amd64. В [`config/triton/config.pbtxt`](config/triton/config.pbtxt)
заданы ONNX Runtime backend, `KIND_CPU`, одна instance, один поток вычисления,
максимальный batch 256 и dynamic batching с preferred sizes 8/32/128.
Очередь может ждать до 1000 мкс ради объединения запросов: это компромисс между
throughput и latency, который нужно измерять под целевой нагрузкой.
[Конфигурация моделей Triton](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html).

После экспорта, на совместимом Linux-хосте:

```bash
docker compose --profile triton up -d --wait triton
curl --fail http://localhost:8001/v2/health/ready
curl --fail http://localhost:8001/v2/models/fraud_lightgbm/versions/5/ready
```

Порты хоста: 8001 — HTTP V2, 8002 — gRPC, 8003 — metrics. API-прокси:

```bash
INFERENCE_BACKEND=triton MODEL_ARTIFACT_DIR=artifacts/inference TRITON_URL=http://localhost:8001 \
  uv run --locked --extra inference uvicorn src.api.main:app --port 8010
```

Для сравнения через тот же HTTP-контракт бенчмарк поддерживает
`--backends lightgbm onnx triton`. Версия в запросе Triton фиксируется из manifest.

### Пересчёт с нуля на Linux

Для воспроизводимого теста без MLflow команда ниже генерирует 10 000 синтетических
строк с seed 42. Первые 8 000 используются для обучения LightGBM, остальные 2 000
для проверки эквивалентности, из них 256 строк выбираются для нагрузки. Модель
сохраняется в `artifacts/week6/` с локальным номером версии 1.

```bash
uv sync --locked --extra inference --group benchmark
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
  uv run --locked --extra inference --group benchmark python -m benchmarks.run --prepare
```

По умолчанию runner выполняет три повтора для каждого сочетания 1/8 клиентов
и batch 1/32. На сценарий выделяется 3 секунды прогрева и 10 секунд замера.
Uvicorn запускается на loopback с одним worker; CPU-инференс использует один
поток. Клиенты httpx переиспользуют соединения и после каждого ответа отправляют
следующий запрос. Runner проверяет HTTP-статус, версию модели и число предсказаний.
Время запроса сохраняется в наносекундах. Через API измеряется весь запрос,
включая транспорт и обработку данных. Прямой замер включает вызов адаптера модели
и преобразование входного массива.

- [Медианы p99 и throughput](reports/week6/summary.md).
- [Отдельные повторы, версии пакетов, входы и хеши модели](reports/week6/results.json).
- [График HTTP-throughput](reports/week6/throughput.svg).
- Исходные тайминги и логи сохраняются в `reports/week6/raw/`.

Результаты относятся к синтетической модели и локальному генератору нагрузки.
Для оценки production SLO нужна нагрузка с контролируемой интенсивностью
на отдельном хосте.

### Дополнительные прогоны

Для сравнения с Triton на том же экспорте:

```bash
TRITON_MODEL_REPOSITORY=./artifacts/week6/model_repository \
  docker compose --profile triton up -d --wait triton
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
  uv run --locked --extra inference --group benchmark python -m benchmarks.run \
  --backends lightgbm onnx triton
```

Профилирование в отдельных процессах после нагрузочного замера:

```bash
for backend in lightgbm onnx onnx-nodes; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --locked --extra inference --group benchmark python -m benchmarks.profile "$backend"
done
```

- [RSS LightGBM](reports/week6/memory_lightgbm.json) и [RSS ONNX Runtime](reports/week6/memory_onnx.json).
- [Распределение ONNX-операторов по execution providers](reports/week6/ort_nodes.json).
- [Проверка CUDA](reports/week6/cuda.json). ONNX Runtime 1.23.2 выполнил
  `TreeEnsembleClassifier` на CPU, хотя `Mul` и перенос данных выполнялись на GPU.
  В отчёте сравниваются CPU-only и гибридный режимы той же версии ONNX Runtime.

```bash
uv pip install --no-deps --target /tmp/fraud-week6-ort-cuda --index-url https://pypi.org/simple \
  onnxruntime-gpu==1.23.2 nvidia-cudnn-cu12==9.28.1.4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=/tmp/fraud-week6-ort-cuda \
  LD_LIBRARY_PATH=/usr/local/cuda/lib64:/tmp/fraud-week6-ort-cuda/nvidia/cudnn/lib \
  .venv/bin/python -m benchmarks.profile cuda
```

Автономный Triton 2.51.0 из `nvidia-pytriton` можно запустить без Docker.
В этом режиме Python-бэкенд объединяет запросы, передаёт общий batch в ONNX
Runtime CPU и разбивает результат обратно по запросам. Используется тот же
ONNX-файл и тот же FastAPI-прокси. Результаты замера относятся к Python-бэкенду
Triton 2.51.0. Compose запускает отдельную конфигурацию Triton 25.08 с нативным
ONNX Runtime backend.

```bash
uv pip install --no-deps --target /tmp/fraud-week6-triton nvidia-pytriton==0.7.0
uv pip install --no-deps --target /tmp/fraud-week6-triton-numpy numpy==1.26.4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg \
  uv run --locked --extra inference --group benchmark python -m benchmarks.triton_python \
  --distribution /tmp/fraud-week6-triton --backend-numpy /tmp/fraud-week6-triton-numpy
```

[Отчёт автономного Triton](reports/week6/triton_python/summary.md).
Прямой замер этого варианта включает HTTP V2 до Triton и обработку очереди.

Для профилей стека можно запустить тот же батч под py-spy:

```bash
for backend in lightgbm onnx; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    uv run --locked --extra inference --group benchmark py-spy record \
    --output "reports/week6/pyspy_${backend}.svg" -- \
    .venv/bin/python -m benchmarks.profile "$backend"
done
```

[LightGBM](reports/week6/pyspy_lightgbm.svg) и [ONNX Runtime](reports/week6/pyspy_onnx.svg).
В этих профилях учитывается запуск Python и импорт библиотек.

### Прямой CUDA-бенчмарк nvForest

`benchmarks.forest` загружает тот же `lightgbm.txt` в nvForest с
`device="gpu"`. В замер включены обе передачи через границу CPU/GPU.
Готовые [результаты nvForest](reports/week6/nvforest.json) получены на
RTX 5080 Laptop GPU с CUDA Toolkit 12.9, nvForest 26.10.0 и CuPy 14.2.0.

```bash
uv pip install --target /tmp/fraud-week6-forest --index-url https://pypi.org/simple \
  nvforest-cu12==26.10.0 cupy-cuda12x==14.2.0
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_PATH=/usr/local/cuda \
  LD_LIBRARY_PATH=/usr/local/cuda/lib64 PYTHONPATH=/tmp/fraud-week6-forest \
  .venv/bin/python -m benchmarks.forest
```

## Публичный датасет: недели 1–4

Подключён [Credit Card Transactions Fraud Detection — Kartik Shenoy](https://www.kaggle.com/datasets/kartik2112/fraud-detection),
версия 1, CC0: Public Domain. Это опубликованный внешний benchmark, созданный
[Sparkov](https://github.com/namebrandon/Sparkov_Data_Generation), **тоже симуляция,
а не реальные операции клиентов банка**. Здесь решается задача антифрода, а не
кредитного скоринга вероятности невозврата кредита. Sparkov подходит существующему
контракту: есть повторяющиеся карты, merchant, время, суммы и фрод-метки.

Исходные файлы уже скачаны в проект; `data/` исключён из Git. В репозитории
сохранён [паспорт источника с SHA-256 и статистикой](datasets/sparkov/source.json).
Скачать заново или проверить локальную копию:

```bash
uv run --locked python -m src.datasets.download
```

Команда не требует Kaggle token. Загружается официальный архив, проверяются
версия и SHA-256 двух исходных CSV. Повторный запуск проверяет кеш и не скачивает
данные заново. Исходный train не везде отсортирован: SQLite сортирует проекцию
на диске, без загрузки полного датасета в RAM, без балансировки и отбора по меткам.
Готовые файлы сортируются по `trans_date_trans_time, trans_num`.

| Файл в `data/public/sparkov/` | Назначение | Строк | Фрод |
|---|---|---:|---:|
| `fraudTrain.csv` | Полный оригинал train | 1296675 | 7506 |
| `fraudTest.csv` | Полный оригинал final test | 555719 | 2145 |
| `train.csv` | Отсортированная проекция train для replay | 1296675 | 7506 |
| `test.csv` | Отсортированная проекция final test | 555719 | 2145 |

### Совместимость и изоляция

Обычная команда генератора продолжает отправлять бесконечную синтетику в
`transactions`, с RUB и прежними правилами. Явный эквивалент:

```bash
uv run --locked python -m src.producer.generator --source synthetic
```

Для Sparkov добавлен `--source sparkov`. Режим конечный: по окончании файла
процесс завершается; `--limit` ограничивает число событий, `--interval` задаёт
задержку. Без `--interval` replay идёт без искусственных пауз. В режиме синтетики
прежняя случайная задержка 0.05–0.3 с сохранена.

| Поле платформы | Откуда берётся в Sparkov |
|---|---|
| `event_id` | Детерминированный UUIDv5 от `trans_num`, отдельный namespace |
| `user_id` | `sparkov:` + SHA-256 `cc_num`, без номера карты в сообщениях |
| `merchant_id` | `sparkov:` + исходный `merchant` |
| `amount` | Исходный `amt`, без пересчёта и конвертации валют |
| `currency` | USD — явная договорённость адаптера для этого набора |
| `timestamp` | `trans_date_trans_time`; наивные часы источника интерпретируются как UTC |
| `is_fraud` | Исходная метка 0/1; правила нашего генератора не применяются |

`FORCE_HOUR` в этом режиме не используется. Исторические даты и интервалы
сохраняются. Поле `unix_time` не используется: его эпоха в источнике расходится
с календарной колонкой. Неизвестный часовой пояс не восстанавливается из данных.
Повторная отправка даёт те же event_id и не увеличивает число строк Postgres.
Kafka key — user_id, чтобы сохранить порядок событий одной карты в partition.

Для полного прогона используются **отдельные** `transactions-sparkov`,
`fraud_sparkov`, файл фич и модель `fraud-lightgbm-sparkov`. Активные данные,
CSV и Staging-модель основного сценария не заменяются. Имена топика и БД нельзя
путать с обычным consumer: используйте команды ниже целиком.

### Неделя 1: Kafka → Pydantic → Postgres

```bash
docker compose up -d kafka postgres
uv run --locked python -m src.datasets.setup
```

Setup создаёт отдельную БД с той же схемой и отдельный Kafka-топик, не очищая
существующие данные. Нужен локальный пользователь Postgres с правом CREATE DATABASE
(стандартный `fraud` из Compose подходит).

Терминал 1 — consumer:

```bash
DATABASE_URL=postgresql+asyncpg://fraud:fraud@localhost:5432/fraud_sparkov \
KAFKA_TOPIC=transactions-sparkov KAFKA_GROUP_ID=fraud-sparkov-v1 \
  uv run --locked python -m src.consumer.main
```

Терминал 2 — replay первых 20 тысяч событий:

```bash
uv run --locked python -m src.producer.generator --source sparkov --limit 20000
```

Проверка после обработки всех сообщений:

```bash
docker compose exec -T postgres psql -U fraud -d fraud_sparkov -c \
  "SELECT count(*), count(*) FILTER (WHERE is_fraud) AS fraud, min(timestamp), max(timestamp) FROM transactions;"
```

На чистой БД ожидается 20000 строк, 150 фрод-событий, период 1–13 января 2019.
Повторите replay: число строк останется прежним. Для всей обучающей части уберите
`--limit`; потребуется больше времени. Дополнительные параметры: `--dataset-path`
для другого подготовленного Sparkov CSV и `--topic` для другого топика.

### Неделя 2: исходные rolling-фичи без изменения SQL

Дождитесь сохранения всех сообщений. Отдельная БД обеспечивает изоляцию истории
и валют. Укажите отдельный выходной файл:

```bash
DATABASE_URL=postgresql+asyncpg://fraud:fraud@localhost:5432/fraud_sparkov \
  uv run --locked python -m src.features.build_dataset --output data/public/sparkov/features.csv
```

`data/dataset.csv` остаётся файлом исходного сценария. Порядок девяти фич,
исключение текущего timestamp и вся логика SQL сохраняются.

### Неделя 3: LightGBM + MLflow + временной holdout

MLflow должен быть запущен по прежней инструкции:

```bash
uv run --locked python -m src.ml.train \
  --dataset data/public/sparkov/features.csv --model-name fraud-lightgbm-sparkov
```

Модель и MLflow experiment имеют отдельное имя. Сплит остаётся временным:
ранние ~80% — train, поздние ~20% — test, без разделения одинаковых timestamps.
Для этого smoke-прогона используется только префикс исходного train. Официальный
`fraudTest.csv` не участвует в обучении и сохраняется для отдельной финальной оценки;
метрики ниже не являются результатом на полном официальном test.

После обучения **подставьте номер версии из логов вместо 1**:

```bash
uv run --locked python scripts/promote_model.py --name fraud-lightgbm-sparkov --version 1
```

Перевод затронет только отдельную модель Sparkov. `FRAUD_THRESHOLD=0.5` остаётся
демонстрационным порогом: PR-AUC и recall при FPR≤1% не означают, что API-порог 0.5 оптимален.

### Неделя 4: отдельный Docker API

```bash
docker compose --profile dataset up -d --build api-sparkov
curl http://localhost:8020/health
curl --fail http://localhost:8020/score -H 'Content-Type: application/json' \
  --data-binary @datasets/sparkov/score-example.json
```

Ожидается `model_loaded: true`, `/score` возвращает 200 и версию Sparkov-модели.
Порт 8020 отделён от основного API (8000) и ONNX API (8010). Пример запроса взят
из реально рассчитанных фич этой выборки, метка в запрос не передаётся.
Для запуска без Docker можно задать `MODEL_NAME=fraud-lightgbm-sparkov` в окружении
Uvicorn; по умолчанию API продолжает загружать `fraud-lightgbm`.

### Результат проверки

[Машиночитаемый отчёт](reports/datasets/sparkov.json): 20000 исходных событий
и 100 повторов прошли Kafka → Pydantic → Postgres, в БД осталось 20000 уникальных
строк. Построены фичи для всех событий; у 2237 строк есть история за предыдущий час.
Исходная `fraud_db` сохранила свои 2258 строк.

| Проверочный временной сплит | Значение |
|---|---:|
| Train / test | 16000 / 4000 |
| Фрод в train / test | 103 / 47 |
| PR-AUC (average precision) | 0.7289 |
| ROC-AUC | 0.9662 |
| recall@FPR≤1% | 0.7234 |

При фиксированном пороге API 0.5 на том же test получены recall **0.5957**
и FPR **0.00304** (0.304%). Это отдельная рабочая точка; recall@FPR≤1% описывает
тестовую кривую. Подбор порога на test и изменение настройки API не выполнялись.

Это результат малого временного среза симулированного датасета с 47 положительными
примерами в test, а не подтверждение качества на реальных банковских операциях.
Тесты адаптера, порядка времени, исходных меток, идемпотентности идентификаторов
и сохранения режима синтетики:

```bash
uv run --locked pytest tests/test_sparkov.py tests/test_train.py tests/test_api.py
```
