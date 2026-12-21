#!/usr/bin/env bash
# Створює .venv, встановлює залежності та копіює .env.example у .env (якщо .env ще немає).
# Запуск з каталогу проєкту:  bash scripts/setup.sh
# Потрібен Python 3.13: з python3 3.15 залежності не встановлюються (немає wheel для onnxruntime).
set -euo pipefail

cd "$(dirname "$0")/.."  # корінь проєкту

PYTHON="${PYTHON:-python3.13}"
if ! command -v "$PYTHON" >/dev/null; then
  echo "Не знайдено $PYTHON. Встановіть Python 3.13 або запустіть: PYTHON=python3 bash scripts/setup.sh" >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "→ Створюю .venv"
  "$PYTHON" -m venv .venv
fi
./.venv/bin/python -m pip install --upgrade pip >/dev/null
./.venv/bin/python -m pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "→ Створено .env з .env.example. Заповніть LLM_PROVIDER і ключ провайдера."
else
  echo "→ .env вже існує, не перезаписую"
fi
echo "✓ Встановлення завершено. Далі: bash scripts/run.sh test"
