"""Завдання 3. Демонстрація захисних механізмів: max_steps, timeout, детекція зациклення.

Використовує scripted LLM (без API і мережі), щоб кожен механізм гарантовано спрацював.
Запуск: python demo_safety.py  → друкує результати і пише safety_trajectory.json
"""

from logger import save_trajectories
from safety import SafetyConfig
from agent import run_agent
from test_safety import ScriptedLLM, tool_call

# LLM, що щоразу просить погоду в новому місті — без ліміту цикл не закінчився б.
def endless(delay_s: float = 0.0) -> ScriptedLLM:
    return ScriptedLLM([tool_call('get_weather', {'city': f'City{i}', 'days': 1}, f'c{i}') for i in range(50)],
                       delay_s=delay_s)

same = tool_call('get_weather', {'city': 'Kyiv', 'days': 1}, 'same')

SCENARIOS = [
    ('DEMO-max_steps', endless(), SafetyConfig(max_steps=3)),
    ('DEMO-timeout', endless(delay_s=0.3), SafetyConfig(max_steps=50, timeout_s=1.0)),
    ('DEMO-loop', ScriptedLLM([same, same, same]), SafetyConfig(max_repeats=3)),
]


def main() -> None:
    loggers = []
    for run_id, llm, cfg in SCENARIOS:
        res = run_agent('Демо захисного механізму', llm, cfg, run_id=run_id)
        loggers.append(res['logger'])
        print(f"{run_id}: stop_reason={res['stop_reason']}, steps={res['steps']}, "
              f"tool_calls={len(res['tool_calls'])}\n  → {res['final']['answer']}")
    save_trajectories(loggers, 'safety_trajectory.json')


if __name__ == '__main__':
    main()
