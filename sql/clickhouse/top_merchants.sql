-- Model alerts, not the synthetic ground-truth label is_fraud.
SELECT
    merchant_id,
    count() AS fraud_alerts,
    round(avg(risk_score), 4) AS avg_risk_score
FROM fraud.transactions FINAL
WHERE timestamp >= now64(6, 'UTC') - INTERVAL 15 MINUTE
    AND timestamp <= now64(6, 'UTC')
    AND is_fraud_predicted = true
GROUP BY merchant_id
ORDER BY fraud_alerts DESC, merchant_id
LIMIT 10;
