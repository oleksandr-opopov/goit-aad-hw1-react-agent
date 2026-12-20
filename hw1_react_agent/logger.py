"""Завдання 3. JSON-логування траєкторії виконання агента."""

import json
import time
from datetime import datetime, timezone

MAX_FIELD_CHARS = 500  # обмеження довжини полів, щоб файл не ріс без меж


class TrajectoryLogger:
    """Збирає кроки одного запуску агента і зберігає їх у JSON."""

    def __init__(self, run_id: str, query: str):
        self.run_id = run_id
        self.query = query
        self.steps: list[dict] = []
        self.start_time = time.monotonic()

    def log_step(self, step_number: int, node_name: str, input_data: str,
                 output_data: str, tool_calls: list[dict] | None = None,
                 duration_ms: int = 0) -> None:
        self.steps.append({
            'step_number': step_number,
            'node_name': node_name,
            'input': str(input_data)[:MAX_FIELD_CHARS],
            'output': str(output_data)[:MAX_FIELD_CHARS],
            'tool_calls': tool_calls or [],
            'timestamp': datetime.now(tz=timezone.utc).isoformat(),
            'duration_ms': duration_ms,
        })

    def to_dict(self) -> dict:
        return {
            'run_id': self.run_id,
            'query': self.query,
            'total_steps': len(self.steps),
            'total_time_ms': int((time.monotonic() - self.start_time) * 1000),
            'trajectory': self.steps,
        }


def save_trajectories(runs: list[TrajectoryLogger], filepath: str = 'trajectory.json') -> None:
    """Записує траєкторії всіх запусків у один файл."""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump({'runs': [r.to_dict() for r in runs]}, f, ensure_ascii=False, indent=2)
    print(f'Trajectory saved: {filepath} ({len(runs)} runs)')
