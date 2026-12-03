SELECT
    toStartOfMinute(timestamp) AS minute_utc,
    count() AS transactions,
    count(risk_score) AS scored,
    countIf(is_fraud_predicted = true) AS fraud_alerts
FROM fraud.transactions FINAL
WHERE timestamp >= now64(6, 'UTC') - INTERVAL 15 MINUTE
    AND timestamp <= now64(6, 'UTC')
GROUP BY minute_utc
ORDER BY minute_utc WITH FILL
    FROM toStartOfMinute(now('UTC') - INTERVAL 15 MINUTE)
    TO toStartOfMinute(now('UTC')) + INTERVAL 1 MINUTE
    STEP INTERVAL 1 MINUTE;
