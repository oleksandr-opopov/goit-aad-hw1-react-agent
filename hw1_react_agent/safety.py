"""Завдання 3. Захисні механізми: max_steps, timeout, детекція зациклення."""

import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field


class SafetyConfig(BaseModel):
    """Ліміти виконання агента. Невалідні значення відхиляються ще до запуску."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    max_steps: int = Field(default=10, ge=1, le=50, description='Скільки разів можна викликати LLM')
    timeout_s: float = Field(default=120.0, gt=0, le=3600, allow_inf_nan=False,
                             description='Загальний тайм-аут одного запуску, секунди')
    max_repeats: int = Field(default=3, ge=2, le=10,
                             description='Скільки однакових tool calls поспіль = зациклення')


def call_key(tool_name: str, args: dict) -> str:
    """Стабільний ключ виклику: назва tool + відсортовані аргументи."""
    payload = json.dumps({'name': tool_name, 'args': args}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.md5(payload.encode('utf-8')).hexdigest()


def is_loop(history: list[str], max_repeats: int) -> bool:
    """True, якщо останні `max_repeats` викликів однакові."""
    if len(history) < max_repeats:
        return False
    last = history[-max_repeats:]
    return len(set(last)) == 1


def is_timed_out(started_at: float, now: float, timeout_s: float) -> bool:
    return now - started_at >= timeout_s
