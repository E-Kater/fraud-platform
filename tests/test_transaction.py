from datetime import UTC, datetime
from uuid import UUID

import pytest
from pydantic import ValidationError

from src.models.transaction import Transaction


def make_transaction(amount: float = 1234.56, currency: str = "RUB") -> Transaction:
    return Transaction(
        user_id="user_1",
        merchant_id="merchant_test_123",
        amount=amount,
        currency=currency,
        timestamp=datetime.now(UTC),
    )


def test_valid_transaction() -> None:
    transaction = make_transaction()

    assert isinstance(transaction.event_id, UUID)
    assert transaction.user_id == "user_1"
    assert transaction.merchant_id == "merchant_test_123"
    assert transaction.amount == 1234.56
    assert transaction.currency == "RUB"
    assert transaction.is_fraud is False


@pytest.mark.parametrize("amount", [0.0, -0.01, -100.0])
def test_non_positive_amount(amount: float) -> None:
    with pytest.raises(ValidationError, match="amount"):
        make_transaction(amount=amount)


def test_default_event_id_is_unique() -> None:
    assert make_transaction().event_id != make_transaction().event_id


def test_currency_too_long() -> None:
    with pytest.raises(ValidationError, match="currency"):
        make_transaction(currency="RUBLE")


def test_json_payload_round_trip() -> None:
    transaction = make_transaction()

    assert Transaction.model_validate(transaction.model_dump(mode="json")) == transaction


def test_amount_string_is_rejected() -> None:
    payload = make_transaction().model_dump(mode="json")
    payload["amount"] = "1234.56"

    with pytest.raises(ValidationError, match="amount"):
        Transaction.model_validate(payload)
