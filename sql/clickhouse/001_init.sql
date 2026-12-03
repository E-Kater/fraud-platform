CREATE DATABASE IF NOT EXISTS fraud;

-- Same event_id always means the same transaction. Version 0 is raw, >=1 is scored.
-- No time partition: even a corrected timestamp must not split duplicates across partitions.
CREATE TABLE IF NOT EXISTS fraud.transactions
(
    event_id UUID,
    user_id String,
    merchant_id String,
    amount Decimal(12, 2),
    currency LowCardinality(String),
    timestamp DateTime64(6, 'UTC'),
    is_fraud Bool,
    risk_score Nullable(Float64),
    is_fraud_predicted Nullable(Bool),
    model_version Nullable(String),
    event_version UInt64,
    kafka_topic LowCardinality(String),
    kafka_partition UInt64,
    kafka_offset UInt64,
    ingested_at DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = ReplacingMergeTree(event_version)
ORDER BY event_id;

-- Transport only: never query this table for analytics (it consumes Kafka messages).
CREATE TABLE IF NOT EXISTS fraud.transactions_kafka
(
    event_id UUID,
    user_id String,
    merchant_id String,
    amount Decimal(12, 2),
    currency String,
    timestamp DateTime64(6, 'UTC'),
    is_fraud Bool,
    risk_score Nullable(Float64),
    is_fraud_predicted Nullable(Bool),
    model_version Nullable(String),
    event_version UInt64
)
ENGINE = Kafka
SETTINGS
    kafka_broker_list = 'kafka:29092',
    kafka_topic_list = 'transactions,scored-transactions',
    kafka_group_name = 'clickhouse-fraud-v1',
    kafka_format = 'JSONEachRow',
    kafka_num_consumers = 1,
    kafka_thread_per_consumer = 1,
    kafka_max_block_size = 10000,
    kafka_flush_interval_ms = 1000,
    kafka_handle_error_mode = 'dead_letter_queue',
    date_time_input_format = 'best_effort';

CREATE MATERIALIZED VIEW IF NOT EXISTS fraud.transactions_mv
TO fraud.transactions AS
SELECT
    event_id,
    user_id,
    merchant_id,
    amount,
    currency,
    timestamp,
    is_fraud,
    risk_score,
    is_fraud_predicted,
    model_version,
    event_version,
    _topic AS kafka_topic,
    _partition AS kafka_partition,
    _offset AS kafka_offset,
    now64(3) AS ingested_at
FROM fraud.transactions_kafka;
