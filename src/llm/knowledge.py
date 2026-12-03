"""Локальные правила и примеры для индекса и fallback."""

from functools import lru_cache
from importlib.resources import files
from typing import Literal

from pydantic import BaseModel, TypeAdapter


class Rule(BaseModel):
    id: str
    title: str
    condition: str
    severity: Literal["medium", "high"]
    description: str

    def document(self) -> str:
        return f"{self.id} {self.title}. {self.condition}. {self.description}"


class Incident(BaseModel):
    id: str
    date: str
    summary: str
    rule_ids: list[str]
    outcome: Literal["confirmed_fraud", "false_positive"]

    def document(self) -> str:
        outcome = "фрод подтверждён" if self.outcome == "confirmed_fraud" else "фрод не подтверждён"
        return f"{self.id} Учебный инцидент. {self.summary} Итог проверки: {outcome}."


@lru_cache(maxsize=1)
def rules() -> list[Rule]:
    return TypeAdapter(list[Rule]).validate_json(
        files("src.llm").joinpath("rules.json").read_text(encoding="utf-8")
    )


@lru_cache(maxsize=1)
def incidents() -> list[Incident]:
    return TypeAdapter(list[Incident]).validate_json(
        files("src.llm").joinpath("incidents.json").read_text(encoding="utf-8")
    )
