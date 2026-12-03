-- Nullable scores exclude unscored raw events; empty input returns NULL, not 0.
SELECT
    count() AS scored_events,
    round(quantileOrNull(0.99)(risk_score), 4) AS risk_score_p99
FROM fraud.transactions FINAL
WHERE timestamp >= now64(6, 'UTC') - INTERVAL 1 HOUR
    AND timestamp <= now64(6, 'UTC')
    AND risk_score IS NOT NULL;
