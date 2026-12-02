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

После очистки таблицы (`TRUNCATE transactions;`) и прогона продюсера 1–2 минуты
в таблице должно быть 300–1800 строк, `fraud_rate` — 0.02–0.06, `bad_merchant > 0`.
Фактический прогон: 541 строка, 23 фрод-строки, fraud_rate 0.0425, bad_merchant 14.
Если fraud_rate выше — проверьте, что таблица была очищена перед прогоном,
иначе данные смешиваются со старыми.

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
иначе — `merchant_????_###`. Метка `is_fraud` срабатывает при попадании
в `FRAUD_MERCHANTS` (2% случаев) или при `amount > 40000` с вероятностью 0.1
(~2% случаев). Ожидаемый fraud_rate — 0.02–0.06; на практике 0.0425 на 541 строке
(23 фрод-строки, 14 casino/crypto merchant). Для обучения модели используется
`scale_pos_weight` и PR-AUC, а не accuracy.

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

