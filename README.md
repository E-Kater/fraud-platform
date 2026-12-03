# fraud-platform

Платформа антифрода для портфолио в банковском антифроде.
Первая неделя: генерация синтетических транзакций, доставка через Kafka,
строгая валидация Pydantic v2 и асинхронное сохранение в Postgres.
`is_fraud` — синтетическая метка по заданной эвристике, ML-скоринга пока нет.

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

Ожидание в логах: `Train: 1806 | test: 452 | метрики: {'pr_auc': 0.256, 'roc_auc': 0.813, 'recall_at_fpr_1pct': 0.022}`. Модель регистрируется в MLflow как `fraud-lightgbm`.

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

Все версии модели (MLflow Registry):

| Версия | Строк | fraud_rate | PR-AUC | ROC-AUC | recall@FPR≤1% | Что изменилось |
|---|---|---|---|---|---|---|
| 1 | 541 | 0.0425 | 0.2365 | 0.8846 | 0.0 | Маленькая выборка, переобучение |
| 2 | 5174 | 0.0417 | 0.0715 | 0.5946 | 0.0465 | Больше данных, сигнал «размылся» |
| 3 | 2750 | 0.0313 | 0.0617 | 0.6170 | 0.0 | random 0.3, ночь не срабатывала |
| 4 | 5042 | 0.0329 | 0.0538 | 0.5892 | 0.0 | random 0.1, ночь не срабатывала |
| **5** | **2258** | **0.1019** | **0.2561** | **0.8127** | **0.022** | **FORCE_HOUR=3 + amount > 30000 × 0.15** |

Версия 5 — лучшая по совокупности: PR-AUC 0.256 (в 2.5 раза выше baseline 0.10), ROC-AUC 0.813. Версия 1 (ROC-AUC 0.88) — переобучение на 541 строке, не обобщается. Версии 2–4 — ночное правило не срабатывало (запуск не в 2–5 UTC), модель не видела сигнала.

Распределение скоров на тесте (версия 5):

| Группа | Средний скор | 90-й / 99-й перцентиль |
|---|---|---|
| Фрод | 0.733 | 90-й: 0.865 |
| Не-фрод | 0.233 | 99-й: 0.841 |

Модель разделяет классы (разрыв средних 0.5), но 1% нормальных транзакций получают скор > 0.84 — это ожидаемо для дисбаланса 10% и синтетики с шумом. Порог 0.5 оптимален: средний скор фрода 0.733, не-фрода 0.233, середина ~0.48.

Примеры запросов:

| Пример | risk_score | is_fraud_predicted | Интерпретация |
|---|---|---|---|
| Ночь + крупная сумма + нет истории (`tx_count_1h=0`) | 0.768 | true | Классический фрод по правилам |
| Ночь + крупная сумма + активная история (`tx_count_1h=3`) | 0.273 | false | Активная история гасит подозрительность |
| День + маленькая сумма + история (`amount=1000, tx_count_1h=2`) | < 0.3 | false | Нормальная транзакция |

`FORCE_HOUR=3` позволяет воспроизводимо тестировать ночное правило. fraud_rate 10% — осознанный выбор: чтобы модель выучила сигнал (ROC-AUC 0.81), нужно достаточно позитивов. В проде фрод 0.1–2%, поэтому используется `scale_pos_weight` и PR-AUC, а не accuracy.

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
