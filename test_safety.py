"""Тести захисних механізмів і обробки помилок (Завдання 3) на scripted LLM — без API і мережі.

Запуск: python -m pytest -q test_safety.py
"""

import time
from typing import Any, Callable

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from agent import EMPTY_ANSWER_TEXT, FinalAnswer, make_llm, run_agent
from logger import MAX_FIELD_CHARS, TrajectoryLogger
from safety import SafetyConfig, call_key, is_loop


class ScriptedLLM:
    """Підміна chat-моделі: повертає заготовлені відповіді по черзі.

    structured: функція, яка виконується замість with_structured_output(...).invoke(...).
    """

    def __init__(self, script: list[AIMessage], delay_s: float = 0.0,
                 structured: Callable[[], Any] | None = None):
        self.script = list(script)
        self.delay_s = delay_s
        self.structured = structured
        self.calls = 0

    def bind_tools(self, tools: Any):
        return self

    def invoke(self, messages: Any):
        self.calls += 1
        time.sleep(self.delay_s)
        if self.script:
            return self.script.pop(0)
        return AIMessage(content='fallback')

    def with_structured_output(self, schema: Any):
        outer = self

        class _Structured:
            def invoke(self, messages: Any):
                if outer.structured is not None:
                    return outer.structured()
                return FinalAnswer(answer='Структурована відповідь', confidence=0.9, sources=['get_weather'])

        return _Structured()


def tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': call_id}])


WEATHER = {'city': 'Kyiv', 'days': 1}


def tools_steps(res: dict) -> list[dict]:
    return [s for s in res['logger'].steps if s['node_name'] == 'tools']


# ── Базовий сценарій і захисні механізми ─────────────────────────
def test_normal_flow_one_tool_then_answer():
    llm = ScriptedLLM([
        tool_call('get_weather', WEATHER, 'c1'),
        AIMessage(content='У Києві 15°C, хмарно.'),
    ])
    res = run_agent('Яка погода у Києві?', llm, run_id='normal')
    assert res['stop_reason'] is None
    assert res['format_error'] is None
    assert res['tool_calls'] == ['get_weather']
    assert res['final']['answer'] == 'Структурована відповідь'
    assert res['logger'].steps[-1]['node_name'] == 'formatter'


def test_max_steps_stops_with_partial_answer():
    # LLM щоразу викликає новий tool з новими аргументами — лише max_steps зупинить цикл.
    script = [tool_call('get_weather', {'city': f'City{i}', 'days': 1}, f'c{i}') for i in range(20)]
    res = run_agent('Погода у багатьох містах', ScriptedLLM(script),
                    SafetyConfig(max_steps=3), run_id='max_steps')
    assert res['stop_reason'] == 'max_steps'
    assert res['steps'] == 3
    assert 'Досягнуто ліміт кроків (3)' in res['final']['answer']
    assert res['final']['confidence'] == 0.0


def test_timeout_between_steps_stops_run():
    script = [tool_call('get_weather', {'city': f'City{i}', 'days': 1}, f'c{i}') for i in range(20)]
    llm = ScriptedLLM(script, delay_s=0.15)
    res = run_agent('Довгий запит', llm, SafetyConfig(max_steps=50, timeout_s=0.2), run_id='timeout')
    assert res['stop_reason'] == 'timeout'
    assert res['steps'] < 50


def test_timeout_interrupts_slow_llm_call():
    # Раніше timeout перевірявся лише між кроками; тепер LLM-виклик обмежений дедлайном.
    llm = ScriptedLLM([AIMessage(content='пізно')], delay_s=2.0)
    t0 = time.monotonic()
    res = run_agent('Повільна модель', llm, SafetyConfig(timeout_s=0.3), run_id='slow')
    elapsed = time.monotonic() - t0
    assert res['stop_reason'] == 'timeout'
    assert elapsed < 1.5, f'граф мав зупинитися близько 0.3 с, а не чекати {elapsed:.2f} с'
    assert 'під час виклику LLM' in res['final']['answer']


def test_loop_detection_blocks_third_identical_call():
    same = tool_call('get_weather', WEATHER, 'same')
    llm = ScriptedLLM([same, same, same, AIMessage(content='не мало б дійти сюди')])
    res = run_agent('Зациклення', llm, SafetyConfig(max_repeats=3), run_id='loop')
    assert res['stop_reason'] == 'loop'
    assert res['tool_calls'] == ['get_weather', 'get_weather']  # третій у state не потрапляє
    assert len(tools_steps(res)) == 2


# ── Помилки tools і невалідні відповіді LLM ──────────────────────
def test_invalid_tool_args_return_error_to_llm_not_crash():
    llm = ScriptedLLM([
        tool_call('get_weather', {'city': 'A', 'days': 1}, 'bad'),  # місто з 1 символу
        AIMessage(content='Уточніть, будь ласка, місто.'),
    ])
    res = run_agent('Погода в A', llm, run_id='invalid')
    assert res['stop_reason'] is None  # граф не впав, агент продовжив роботу
    assert 'at least 2' in tools_steps(res)[0]['output']


def test_unknown_city_error_reaches_llm():
    llm = ScriptedLLM([
        tool_call('get_weather', {'city': 'Paris', 'days': 1}, 'p'),
        AIMessage(content='Погоду для Парижа не знайдено.'),
    ])
    res = run_agent('Погода в Парижі', llm, run_id='unknown_city')
    assert res['stop_reason'] is None
    assert 'не знайдено' in tools_steps(res)[0]['output']


def test_unknown_tool_name_is_reported_not_fatal():
    # LLM вигадала tool, якого немає.
    llm = ScriptedLLM([
        tool_call('book_hotel', {'city': 'Kyiv'}, 'h'),
        AIMessage(content='Готель не можу забронювати.'),
    ])
    res = run_agent('Забронюй готель', llm, run_id='unknown_tool')
    assert res['stop_reason'] is None
    assert tools_steps(res), 'очікувався крок tools із помилкою'


def test_structured_output_failure_falls_back_to_text():
    def broken():
        # Імітація: модель повернула JSON без обов'язкового поля confidence.
        FinalAnswer.model_validate({'answer': 'Відповідь'})

    llm = ScriptedLLM([AIMessage(content='Відповідь у вільному тексті.')], structured=broken)
    res = run_agent('Питання', llm, run_id='fallback')
    assert res['format_error'] is not None
    assert 'ValidationError' in res['format_error']
    assert res['final']['answer'] == 'Відповідь у вільному тексті.'
    assert res['final']['confidence'] == pytest.approx(0.3)


def test_structured_output_wrong_type_falls_back():
    llm = ScriptedLLM([AIMessage(content='Текст')], structured=lambda: {'answer': 'dict, не модель'})
    res = run_agent('Питання', llm, run_id='wrong_type')
    assert res['format_error'] is not None
    assert res['final']['answer'] == 'Текст'


def _garbage_output():
    raise ValueError('сервер повернув сміття')


def test_fallback_sources_list_used_tools():
    llm = ScriptedLLM([
        tool_call('get_weather', WEATHER, 'w'),
        AIMessage(content='У Києві 15°C.'),
    ], structured=_garbage_output)
    res = run_agent('Погода', llm, run_id='fallback_sources')
    assert res['final']['sources'] == ['get_weather']


def test_empty_text_gets_placeholder_answer():
    llm = ScriptedLLM([AIMessage(content='   ')], structured=_garbage_output)
    res = run_agent('Порожня відповідь', llm, run_id='empty')
    assert res['final']['answer'] == EMPTY_ANSWER_TEXT


# ── Конфігурація (Pydantic) ──────────────────────────────────────
@pytest.mark.parametrize('kwargs', [
    {'max_steps': 0}, {'max_steps': 999},
    {'timeout_s': 0}, {'timeout_s': -1}, {'timeout_s': float('nan')},
    {'max_repeats': 1},
    {'unknown_field': 1},
])
def test_safety_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValidationError):
        SafetyConfig(**kwargs)


def test_safety_config_is_immutable():
    cfg = SafetyConfig()
    with pytest.raises(ValidationError):
        cfg.max_steps = 5


def test_run_agent_rejects_empty_query():
    with pytest.raises(ValueError, match='Порожній запит'):
        run_agent('   ', ScriptedLLM([]), run_id='empty_query')


# ── Допоміжні функції і логер ────────────────────────────────────
def test_call_key_ignores_argument_order():
    assert call_key('get_weather', {'city': 'Kyiv', 'days': 1}) == call_key('get_weather', {'days': 1, 'city': 'Kyiv'})


def test_call_key_differs_for_different_args():
    assert call_key('get_weather', {'city': 'Kyiv'}) != call_key('get_weather', {'city': 'Lviv'})


def test_is_loop_needs_enough_history():
    assert is_loop(['a', 'a'], 3) is False
    assert is_loop(['a', 'a', 'a'], 3) is True
    assert is_loop(['a', 'b', 'a', 'a'], 3) is False


def test_logger_truncates_long_fields():
    log = TrajectoryLogger('r', 'q')
    log.log_step(1, 'agent', 'x' * 2000, 'y' * 2000)
    step = log.steps[0]
    assert len(step['input']) == MAX_FIELD_CHARS
    assert len(step['output']) == MAX_FIELD_CHARS


def test_trajectory_output_has_no_raw_repr_for_tool_calls():
    llm = ScriptedLLM([tool_call('get_weather', WEATHER, 'c1'), AIMessage(content='ok')])
    res = run_agent('Погода', llm, run_id='no_repr')
    agent_steps = [s for s in res['logger'].steps if s['node_name'] == 'agent']
    assert agent_steps[0]['output'] == 'tool_calls: get_weather'
    assert "'id'" not in agent_steps[0]['output']


# ── Вибір LLM-провайдера ─────────────────────────────────────────
def test_make_llm_unknown_provider_lists_options():
    with pytest.raises(ValueError, match='Доступні'):
        make_llm('nonexistent')


@pytest.mark.parametrize('provider, env_key', [
    ('opencode-go', 'OPENCODE_API_KEY'),
    ('openai', 'OPENAI_API_KEY'),
    ('mistral', 'MISTRAL_API_KEY'),
])
def test_make_llm_missing_key_raises_clear_error(monkeypatch, provider, env_key):
    monkeypatch.delenv(env_key, raising=False)
    with pytest.raises(ValueError, match=env_key):
        make_llm(provider)


def test_make_llm_gemini_missing_key_raises(monkeypatch):
    monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    with pytest.raises(ValueError, match='GOOGLE_API_KEY'):
        make_llm('gemini')


def test_opencode_go_missing_ca_bundle_file_raises(monkeypatch):
    monkeypatch.setenv('OPENCODE_API_KEY', 'test-key')
    monkeypatch.setenv('OPENCODE_CA_BUNDLE', '/nonexistent/ca.pem')
    with pytest.raises(ValueError, match='неіснуючий файл'):
        make_llm('opencode-go')


def test_opencode_go_constructs_without_network(monkeypatch):
    monkeypatch.setenv('OPENCODE_API_KEY', 'test-key')
    monkeypatch.delenv('OPENCODE_CA_BUNDLE', raising=False)
    llm = make_llm('opencode-go')
    assert str(llm.openai_api_base).startswith('https://opencode.ai/inference/go/')
