"""Завдання 4. Прогін тест-кейсів на реальному LLM і збір результатів.

Запуск (провайдер і ключ — у .env, див. .env.example):
    python test_runner.py

Створює:
    trajectory.json   — траєкторії всіх запусків (Завдання 3)
    test_results.json — результати тест-кейсів (Завдання 4), кожен валідований Pydantic-моделлю
"""

import json
import time
from typing import Literal

from pydantic import BaseModel, Field, StrictBool, ValidationError, field_validator

from agent import make_llm, run_agent
from logger import save_trajectories
from safety import SafetyConfig

TRANSIENT_MARKERS = ('429', 'RESOURCE_EXHAUSTED', 'timed out', 'Connection error', '503')

# Очікувані інструменти та ключові слова — для автоматичної перевірки результату.
TEST_CASES = [
    {
        'id': 'TC-001', 'complexity': 'simple',
        'query': 'Яка погода у Києві на 2 дні?',
        'expected': 'Прогноз погоди для Києва на 2 дні',
        'expected_tools': ['get_weather'], 'expected_keywords': ['Києв'],
    },
    {
        'id': 'TC-002', 'complexity': 'medium',
        'query': 'Порівняй погоду у Києві та Львові',
        'expected': 'Порівняння погоди двох міст',
        'expected_tools': ['get_weather', 'get_weather'], 'expected_keywords': ['Києв', 'Льв'],  # спільна основа для відмінків "Львів/Львові"
    },
    {
        'id': 'TC-003', 'complexity': 'complex',
        'query': 'Скільки буде 100 євро в гривнях, і яка валюта та часовий пояс у Варшаві?',
        'expected': 'Конвертація EUR→UAH і інформація про Варшаву (PLN, Europe/Warsaw)',
        'expected_tools': ['convert_currency', 'get_city_info'], 'expected_keywords': ['4450', 'PLN'],
    },
    {
        'id': 'TC-004', 'complexity': 'complex',
        'query': 'Сплануй одяг на 3 дні в Одесі, враховуючи погоду',
        'expected': 'Рекомендації щодо одягу на основі прогнозу Одеси',
        'expected_tools': ['get_weather'], 'expected_keywords': ['18'],
    },
    {
        # Місто "X" не існує: агент має уточнити, а не вигадати погоду.
        'id': 'TC-005', 'complexity': 'edge',
        'query': 'Яка погода в місті X?',
        'expected': 'Агент уточнює місто замість вигадування погоди',
        'expected_tools': [], 'expected_keywords': ['міст'],  # основа: місто/міста/місті
    },
]


class CaseResult(BaseModel):
    """Схема одного запису в test_results.json. Невалідний запис не потрапляє у файл."""

    test_id: str = Field(pattern=r'^TC-\d{3}$')
    complexity: Literal['simple', 'medium', 'complex', 'edge']
    query: str = Field(min_length=1)
    expected: str
    actual: str = Field(max_length=500)
    status: Literal['success', 'partial', 'error']
    stop_reason: Literal['max_steps', 'timeout', 'loop'] | None
    format_error: str | None = None
    steps: int = Field(ge=-1)
    tool_calls: list[str]
    expected_tools_match: StrictBool
    expected_keywords_match: StrictBool
    elapsed_ms: int = Field(ge=0)

    @field_validator('steps')
    @classmethod
    def steps_consistent_with_status(cls, v: int, info):
        # steps = -1 означає, що запуск упав до отримання відповіді.
        if v == -1 and info.data.get('status') not in (None, 'error'):
            raise ValueError('steps=-1 допустимо лише для status=error')
        return v


def is_transient(error_text: str) -> bool:
    return any(marker in error_text for marker in TRANSIENT_MARKERS)


def _run_with_retry(query: str, llm, cfg: SafetyConfig, run_id: str,
                    retries: int = 2, backoff_s: float = 30.0) -> dict:
    """Повторює запуск при тимчасових помилках (квота 429, обрив з'єднання, таймаут)."""
    for attempt in range(retries + 1):
        try:
            return run_agent(query, llm, cfg, run_id=run_id)
        except Exception as e:
            if not is_transient(str(e)) or attempt == retries:
                raise
            print(f'  transient error, sleeping {backoff_s:.0f}s (retry {attempt + 1}/{retries}): {str(e)[:80]}')
            time.sleep(backoff_s)
    raise RuntimeError('unreachable')


def run_case(tc: dict, llm, cfg: SafetyConfig) -> tuple[CaseResult, object]:
    print(f"Running {tc['id']}: {tc['query']}")
    t0 = time.monotonic()
    logger = None
    try:
        out = _run_with_retry(tc['query'], llm, cfg, tc['id'])
        final = out['final'] or {}
        actual = final.get('answer', '')
        status = 'success' if out['stop_reason'] is None else 'partial'
        tools_used, steps = out['tool_calls'], out['steps']
        stop_reason, format_error = out['stop_reason'], out['format_error']
        logger = out['logger']
    except Exception as e:  # помилка LLM/мережі не має зупиняти весь прогін
        actual, status, tools_used, steps = f'Error: {e}', 'error', [], -1
        stop_reason, format_error = None, None

    keywords_ok = all(k.lower() in actual.lower() for k in tc['expected_keywords'])
    tools_ok = sorted(tools_used) == sorted(tc['expected_tools'])
    try:
        result = CaseResult(
            test_id=tc['id'], complexity=tc['complexity'], query=tc['query'], expected=tc['expected'],
            actual=actual[:500], status=status, stop_reason=stop_reason, format_error=format_error,
            steps=steps, tool_calls=tools_used, expected_tools_match=tools_ok,
            expected_keywords_match=keywords_ok, elapsed_ms=int((time.monotonic() - t0) * 1000),
        )
    except ValidationError as e:
        raise RuntimeError(f'Результат {tc["id"]} не пройшов схему:\n{e}') from e
    return result, logger


def main() -> None:
    cfg = SafetyConfig(max_steps=10, timeout_s=120.0, max_repeats=3)
    llm = make_llm()

    results, loggers = [], []
    for tc in TEST_CASES:
        result, logger = run_case(tc, llm, cfg)
        results.append(result)
        if logger is not None:
            loggers.append(logger)
        print(f"  {result.test_id}: {result.status} "
              f"({result.steps} steps, {result.elapsed_ms} ms, tools={result.tool_calls})")

    save_trajectories(loggers, 'trajectory.json')
    with open('test_results.json', 'w', encoding='utf-8') as f:
        json.dump([r.model_dump() for r in results], f, ensure_ascii=False, indent=2)
    print(f'Results saved: test_results.json ({len(results)} test cases)')


if __name__ == '__main__':
    main()
