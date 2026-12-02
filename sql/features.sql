-- name: build_dataset
-- RANGE учитывает реальное время, ROWS — количество строк.
-- EXCLUDE GROUP исключает текущую транзакцию и все строки с тем же timestamp.
-- История окна: [timestamp - interval, timestamp), без текущего события.
SELECT
    tx.event_id,
    tx.user_id,
    tx.merchant_id,
    tx.amount,
    tx.timestamp,
    tx.is_fraud,
    COUNT(*) OVER history_1h AS tx_count_1h,
    COALESCE(SUM(tx.amount) OVER history_1h, 0) AS tx_sum_1h,
    COALESCE(SUM(tx.amount) OVER history_24h, 0) AS tx_sum_24h,
    COUNT(*) OVER history_24h AS tx_count_24h,
    COALESCE(AVG(tx.amount) OVER history_7d, 0) AS avg_amount_7d,
    CASE WHEN NOT EXISTS (
        SELECT 1
        FROM transactions AS past
        WHERE past.user_id = tx.user_id
          AND past.merchant_id = tx.merchant_id
          AND past.timestamp < tx.timestamp
    ) THEN 1 ELSE 0 END AS is_new_merchant,
    CAST(EXTRACT(HOUR FROM tx.timestamp AT TIME ZONE 'UTC') AS INTEGER) AS hour_of_day,
    CAST(EXTRACT(DOW FROM tx.timestamp AT TIME ZONE 'UTC') AS INTEGER) AS day_of_week
FROM transactions AS tx
WINDOW
    history_1h AS (
        PARTITION BY tx.user_id ORDER BY tx.timestamp
        RANGE BETWEEN INTERVAL '1 hour' PRECEDING AND CURRENT ROW EXCLUDE GROUP
    ),
    history_24h AS (
        PARTITION BY tx.user_id ORDER BY tx.timestamp
        RANGE BETWEEN INTERVAL '24 hours' PRECEDING AND CURRENT ROW EXCLUDE GROUP
    ),
    history_7d AS (
        PARTITION BY tx.user_id ORDER BY tx.timestamp
        RANGE BETWEEN INTERVAL '168 hours' PRECEDING AND CURRENT ROW EXCLUDE GROUP
    )
ORDER BY tx.timestamp, tx.event_id;

-- name: dataset_stats
-- Отдельный запрос для ручной сверки состава исходной таблицы.
SELECT
    COUNT(*) AS row_count,
    COUNT(*) FILTER (WHERE is_fraud) AS fraud_count,
    COALESCE(AVG(CAST(is_fraud AS INTEGER)), 0) AS fraud_rate
FROM transactions;
