#!/usr/bin/env bash
# Пакує здачу ДЗ 1 у zip: HW1_<Прізвище>.zip. Архів містить папку hw1_react_agent/.
# Секрети (.env*), .venv, кеші й локальні службові файли виключено.
# Запуск з каталогу проєкту:  bash scripts/package.sh Прізвище
set -euo pipefail

cd "$(dirname "$0")/.."  # корінь проєкту
SURNAME="${1:?Вкажіть прізвище: bash scripts/package.sh Прізвище}"
OUT="$(cd .. && pwd)/HW1_${SURNAME}.zip"  # архів лежить поруч із каталогом проєкту

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
DEST="$STAGE/hw1_react_agent"

rsync -a \
  --exclude '.env' --exclude '.env.*' --exclude '.venv/' --exclude '__pycache__/' \
  --exclude '.pytest_cache/' --exclude '.idea/' --exclude '.DS_Store' --exclude '.gitignore' \
  --exclude 'scripts/package.sh' \
  ./ "$DEST/"

rm -f "$OUT"
(cd "$STAGE" && zip -qr "$OUT" hw1_react_agent)

LISTING="$(unzip -l "$OUT")"
if grep -qE "/\.env|\.venv/|__pycache__" <<<"$LISTING"; then
  echo "✗ У архіві є секрети або локальні артефакти — перевірте $OUT" >&2
  exit 1
fi
echo "✓ Створено $OUT"
unzip -l "$OUT" | tail -1
