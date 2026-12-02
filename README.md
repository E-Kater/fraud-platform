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
Между отправками выдерживается случайная пауза от 0.05 до 0.3 секунды.
В `generate_transaction()` тип merchant выбирается одним случайным числом:

- 4% — `merchant_casino_<id>`, где `id` от 1 до 100.
- 4% — `merchant_crypto_<id>`, где `id` от 1 до 100.
- 92% — обычный merchant по шаблону Faker `merchant_????_###`.

`is_fraud=True`, если merchant содержит любой префикс из `FRAUD_MERCHANTS`
(`merchant_casino_` или `merchant_crypto_`) либо сумма больше 30 000 RUB
и независимая случайная проверка с вероятностью 0.3 успешна.

На большой выборке новых событий ожидаемый `fraud_rate` — около **19%**:
`0.08 + 0.92 × P(amount > 30000) × 0.3 ≈ 0.1904`.
Таким образом, 8% — доля «плохих» merchants, а не итоговая доля fraud.
На малых выборках результат колеблется; запрос по всей таблице также учитывает
транзакции, сохранённые предыдущей версией генератора.

Consumer проверяет сообщения и пропускает невалидные JSON и транзакции с записью
предупреждения в лог. UUID и дата принимаются в строковом формате JSON; остальные
поля валидируются строго, неизвестные поля запрещены.
После commit в Postgres consumer подтверждает Kafka offset: доставка at-least-once.
`ON CONFLICT (event_id) DO NOTHING` делает повторную обработку события идемпотентной.
При ошибке БД consumer завершится без подтверждения текущего сообщения;
после перезапуска оно будет прочитано повторно.

Конфигурация загружается из `.env`; список переменных приведён в `.env.example`.
Для адресов по умолчанию producer и consumer запускаются на хосте.
