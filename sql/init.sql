CREATE TABLE transactions (
    event_id UUID PRIMARY KEY,
    user_id TEXT NOT NULL,
    merchant_id TEXT NOT NULL,
    amount NUMERIC(12,2) NOT NULL,
    currency TEXT NOT NULL DEFAULT 'RUB',
    timestamp TIMESTAMPTZ NOT NULL,
    is_fraud BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX idx_transactions_user_ts ON transactions (user_id, timestamp DESC);
CREATE INDEX idx_transactions_ts ON transactions (timestamp DESC);
