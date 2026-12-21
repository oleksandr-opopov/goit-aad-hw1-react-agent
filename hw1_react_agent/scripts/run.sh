#!/usr/bin/env bash
# Запуск проєкту ДЗ 1 (ReAct-агент).
#   bash scripts/run.sh test   — офлайн-тести (без API і мережі)
#   bash scripts/run.sh demo   — демо захисних механізмів (scripted LLM, створює safety_trajectory.json)
#   bash scripts/run.sh live   — тест-кейси на реальному LLM (LLM_PROVIDER з .env; створює test_results.json)
set -euo pipefail

cd "$(dirname "$0")/.."  # корінь проєкту
PY=./.venv/bin/python
if [ ! -x "$PY" ]; then
  echo "Немає .venv. Спочатку: bash scripts/setup.sh" >&2
  exit 1
fi

MODE="${1:-test}"
case "$MODE" in
  test)
    "$PY" -m pytest -q test_tools.py test_safety.py test_results_schema.py ;;
  demo)
    "$PY" demo_safety.py ;;
  live)
    # Змінні з .env (значення не виводяться). Вже задані в оточенні змінні мають пріоритет.
    if [ -f .env ]; then set -a; . ./.env; set +a; fi
    if [ -z "${LLM_PROVIDER:-}" ]; then
      echo "Задайте LLM_PROVIDER у .env або в оточенні (наприклад, gemini)." >&2
      exit 1
    fi
    "$PY" test_runner.py ;;
  *)
    echo "Використання: bash scripts/run.sh [test|demo|live]" >&2
    exit 1 ;;
esac
