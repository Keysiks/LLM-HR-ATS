"""Pydantic-схемы структурированного ответа судьи."""

from typing import Literal

from pydantic import BaseModel, Field


def _label_field():
    return Field(description="Степень соответствия резюме вакансии")


class JudgeResponse(BaseModel):
    """Оценка соответствия резюме вакансии."""

    label: Literal["Good Fit", "Potential Fit", "No Fit"] = _label_field()
    summary: str = Field(description="2-3 предложения с обоснованием выбранного класса")


class JudgeResponseCoT(BaseModel):
    """Оценка с цепочкой рассуждений (CoT)."""

    reasoning: str = Field(description="Пошаговое обоснование оценки")
    label: Literal["Good Fit", "Potential Fit", "No Fit"] = _label_field()
    summary: str = Field(description="1 предложение с итоговым выводом")
