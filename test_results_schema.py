"""Тести схеми результатів (Pydantic) і файлів, які здаються: test_results.json, trajectory.json.

Запуск: python -m pytest -q test_results_schema.py
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from test_runner import TEST_CASES, CaseResult, is_transient

HERE = Path(__file__).parent


def valid_payload(**overrides) -> dict:
    base = dict(
        test_id='TC-001', complexity='simple', query='Погода', expected='Прогноз',
        actual='У Києві 15°C', status='success', stop_reason=None, format_error=None,
        steps=2, tool_calls=['get_weather'], expected_tools_match=True,
        expected_keywords_match=True, elapsed_ms=120,
    )
    base.update(overrides)
    return base


def test_valid_payload_accepted():
    assert CaseResult(**valid_payload()).test_id == 'TC-001'


@pytest.mark.parametrize('overrides', [
    {'test_id': 'T1'},                 # неправильний формат id
    {'complexity': 'hard'},            # поза enum
    {'status': 'ok'},                  # поза enum
    {'stop_reason': 'crash'},          # невідома причина зупинки
    {'steps': -5},                     # менше -1
    {'elapsed_ms': -1},
    {'query': ''},
    {'actual': 'x' * 501},             # перевищує max_length
    {'expected_tools_match': 'yes'},   # bool не приводимо з рядка
])
def test_invalid_payload_rejected(overrides):
    with pytest.raises(ValidationError):
        CaseResult(**valid_payload(**overrides))


def test_steps_minus_one_only_for_error_status():
    with pytest.raises(ValidationError, match='лише для status=error'):
        CaseResult(**valid_payload(steps=-1, status='success'))
    assert CaseResult(**valid_payload(steps=-1, status='error', actual='Error: 429')).steps == -1


def test_test_cases_have_unique_valid_ids_and_complexity():
    ids = [tc['id'] for tc in TEST_CASES]
    assert len(ids) == len(set(ids))
    assert 3 <= len(TEST_CASES) <= 5, 'ДЗ вимагає 3–5 тест-кейсів'
    assert all(tc['complexity'] in {'simple', 'medium', 'complex', 'edge'} for tc in TEST_CASES)


@pytest.mark.parametrize('text, expected', [
    ('Error calling model (RESOURCE_EXHAUSTED): 429', True),
    ('Connection error.', True),
    ('ValueError: Не задано OPENAI_API_KEY', False),
    ('Empty query', False),
])
def test_transient_error_classification(text, expected):
    assert is_transient(text) is expected


def test_results_file_matches_schema_if_present():
    path = HERE / 'test_results.json'
    if not path.exists():
        pytest.skip('test_results.json ще не згенеровано (запустіть test_runner.py)')
    records = json.loads(path.read_text(encoding='utf-8'))
    assert len(records) == len(TEST_CASES)
    for rec in records:
        CaseResult(**rec)  # кинеться ValidationError, якщо запис не відповідає схемі


def test_trajectory_file_has_required_fields_if_present():
    path = HERE / 'trajectory.json'
    if not path.exists():
        pytest.skip('trajectory.json ще не згенеровано (запустіть test_runner.py)')
    data = json.loads(path.read_text(encoding='utf-8'))
    required = {'step_number', 'node_name', 'input', 'output', 'tool_calls', 'timestamp', 'duration_ms'}
    for run in data['runs']:
        assert run['total_steps'] == len(run['trajectory'])
        for step in run['trajectory']:
            assert required <= set(step), f"{run['run_id']}: бракує полів {required - set(step)}"
